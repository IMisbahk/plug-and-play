// Package keys provides multi-tenant API key storage, authentication, rate
// limiting, and usage accounting for the pnp proxy.
//
// Secrets are generated as sk-pnp-<base64url> and are never persisted: the
// store keeps only a SHA-256 hash and a short display prefix. Callers should
// treat Credential.Secret as write-once data and must not log it.
//
// Monthly budget admission is per request. Allow and Authorize set
// Decision.Reservation when they hold budget. Manager.Reconcile and
// Manager.Release settle that ReservationID only: an unknown or already settled
// ID is a no-op, a Reconcile error leaves the hold in place, and neither call
// affects any other in-flight request. Manager.RecordUsage appends the ledger
// and does not settle holds. Release returns the monthly estimate and does not
// refund RPM or TPM. Store.RecordUsage is the ledger write and is unchanged.
package keys

import (
	"context"
	"crypto/rand"
	"database/sql"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	_ "modernc.org/sqlite"
)

// Key roles understood by the proxy and control plane.
const (
	RoleAdmin   = "admin"
	RoleTenant  = "tenant"
	RoleService = "service"
)

// Store errors. They deliberately contain no credential material.
var (
	ErrKeyNotFound     = errors.New("keys: key not found")
	ErrKeyRevoked      = errors.New("keys: key is revoked")
	ErrInvalidName     = errors.New("keys: name must not be empty")
	ErrInvalidRole     = errors.New("keys: invalid role")
	ErrInvalidLimit    = errors.New("keys: limits must be non-negative")
	ErrInvalidUsage    = errors.New("keys: usage counters must be non-negative")
	ErrInvalidKeyID    = errors.New("keys: key id must not be empty")
	ErrInvalidDatabase = errors.New("keys: database path must not be empty")
)

const (
	schemaVersion = 1
	hashSize      = 32
)

// Key is the public metadata for an API key. The cryptographic hash is kept
// unexported so JSON snapshots and %+v logging never reveal it.
type Key struct {
	ID                 string    `json:"id"`
	Name               string    `json:"name"`
	Prefix             string    `json:"prefix"`
	Role               string    `json:"role"`
	RPM                int       `json:"rpm"`
	TPM                int       `json:"tpm"`
	MonthlyTokenBudget int64     `json:"monthly_token_budget,omitempty"`
	CreatedAt          time.Time `json:"created_at"`
	ExpiresAt          time.Time `json:"expires_at,omitzero"`
	RotatedAt          time.Time `json:"rotated_at,omitzero"`
	RevokedAt          time.Time `json:"revoked_at,omitzero"`

	hash [hashSize]byte
}

// Active reports whether the key may be used at at. An expired or revoked key
// is never active; zero ExpiresAt means no expiry.
func (k Key) Active(at time.Time) bool {
	if k.Revoked() {
		return false
	}
	return !k.Expired(at)
}

// Revoked reports whether the key has been revoked.
func (k Key) Revoked() bool { return !k.RevokedAt.IsZero() }

// Expired reports whether the key has expired at at. ExpiresAt equal to at is
// considered expired.
func (k Key) Expired(at time.Time) bool {
	return !k.ExpiresAt.IsZero() && !at.Before(k.ExpiresAt)
}

// CreateRequest describes a new credential. A zero RPM, TPM, or
// MonthlyTokenBudget means unlimited; zero ExpiresAt means the key never
// expires.
type CreateRequest struct {
	Name               string
	Role               string
	RPM                int
	TPM                int
	MonthlyTokenBudget int64
	ExpiresAt          time.Time
}

// Credential is returned exactly once when a key is minted or rotated. Secret
// is the plaintext sk-pnp- token; it is not stored anywhere.
type Credential struct {
	Key    Key    `json:"key"`
	Secret string `json:"secret"`
}

// String redacts the plaintext secret so accidental logging is safe.
func (c Credential) String() string {
	return fmt.Sprintf("Credential{key:%q prefix:%q}", c.Key.ID, c.Key.Prefix)
}

// GoString redacts the plaintext secret for %#v formatting.
func (c Credential) GoString() string { return c.String() }

// Format redacts the secret for every fmt verb, including %+v and %q.
// encoding/json still emits Secret once so the operator can copy a newly
// minted key; that payload must not be written to logs or telemetry.
func (c Credential) Format(f fmt.State, _ rune) {
	fmt.Fprint(f, c.String())
}

// Usage is a set of counters for one key. Requests is the number of completed
// proxy requests; token fields are additive.
type Usage struct {
	Requests         int64 `json:"requests"`
	PromptTokens     int64 `json:"prompt_tokens"`
	CompletionTokens int64 `json:"completion_tokens"`
	TotalTokens      int64 `json:"total_tokens"`
}

// Normalized returns u with TotalTokens at least PromptTokens+CompletionTokens.
func (u Usage) Normalized() Usage {
	if sum := u.PromptTokens + u.CompletionTokens; u.TotalTokens < sum {
		u.TotalTokens = sum
	}
	return u
}

// Tokens returns the normalized total token count.
func (u Usage) Tokens() int64 { return u.Normalized().TotalTokens }

// Validate rejects negative counters.
func (u Usage) Validate() error {
	if u.Requests < 0 || u.PromptTokens < 0 || u.CompletionTokens < 0 || u.TotalTokens < 0 {
		return ErrInvalidUsage
	}
	return nil
}

// Option configures a Store.
type Option func(*Store)

// WithClock injects a clock. It is intended for deterministic tests.
func WithClock(now func() time.Time) Option {
	return func(s *Store) {
		if now != nil {
			s.now = now
		}
	}
}

// WithRand injects the entropy source used for IDs and secrets.
func WithRand(r io.Reader) Option {
	return func(s *Store) {
		if r != nil {
			s.rand = r
		}
	}
}

// Store is a pure-Go SQLite key database. It is safe for concurrent use. The
// in-memory authentication cache lives in Authenticator, so reads of the
// hot-path do not touch SQLite.
type Store struct {
	db     *sql.DB
	path   string
	now    func() time.Time
	rand   io.Reader
	randMu sync.Mutex
	// mu serializes create, rotate, and revoke so a rotated secret cannot be
	// overwritten by an overlapping rotation that already read the old row.
	mu sync.Mutex
	// version increments after every mutation that changes visible key
	// metadata. Authenticator uses it to fail closed if its snapshot is stale.
	version atomic.Uint64
}

// Open opens (and migrates) a SQLite key store. The special path ":memory:"
// creates an ephemeral database; every other path is a file that is forced to
// 0600, with its parent directory created as 0700.
func Open(path string, opts ...Option) (*Store, error) {
	path = strings.TrimSpace(path)
	if path == "" {
		return nil, ErrInvalidDatabase
	}
	s := &Store{
		path: path,
		now:  time.Now,
		rand: rand.Reader,
	}
	for _, opt := range opts {
		opt(s)
	}
	if s.now == nil {
		s.now = time.Now
	}
	if s.rand == nil {
		s.rand = rand.Reader
	}
	s.version.Store(1)
	if err := s.prepareFilesystem(); err != nil {
		return nil, err
	}
	db, err := sql.Open("sqlite", path)
	if err != nil {
		return nil, fmt.Errorf("keys: open database: %w", err)
	}
	// A single connection keeps PRAGMA state deterministic and makes
	// ":memory:" behave correctly. The hot paths are lock-free, so database
	// contention is limited to lifecycle and usage-ledger writes.
	db.SetMaxOpenConns(1)
	db.SetMaxIdleConns(1)
	if err := db.PingContext(context.Background()); err != nil {
		_ = db.Close()
		return nil, fmt.Errorf("keys: connect database: %w", err)
	}
	s.db = db
	for _, pragma := range []string{
		"PRAGMA journal_mode=WAL",
		"PRAGMA synchronous=FULL",
		"PRAGMA foreign_keys=ON",
		"PRAGMA busy_timeout=5000",
		"PRAGMA temp_store=MEMORY",
	} {
		if _, err := db.ExecContext(context.Background(), pragma); err != nil {
			_ = db.Close()
			return nil, fmt.Errorf("keys: configure database: %w", err)
		}
	}
	if err := s.migrate(context.Background()); err != nil {
		_ = db.Close()
		return nil, err
	}
	if err := s.secureFiles(); err != nil {
		_ = db.Close()
		return nil, err
	}
	return s, nil
}

// prepareFilesystem creates private parent directories and pre-creates the
// database with 0600 before SQLite opens it.
func (s *Store) prepareFilesystem() error {
	if isMemoryPath(s.path) {
		return nil
	}
	dir := filepath.Dir(s.path)
	if dir != "." && dir != "" {
		if err := os.MkdirAll(dir, 0700); err != nil {
			return fmt.Errorf("keys: create database directory: %w", err)
		}
	}
	f, err := os.OpenFile(s.path, os.O_CREATE|os.O_RDWR, 0600)
	if err != nil {
		return fmt.Errorf("keys: create database file: %w", err)
	}
	if err := f.Close(); err != nil {
		return fmt.Errorf("keys: close database file: %w", err)
	}
	if err := os.Chmod(s.path, 0600); err != nil {
		return fmt.Errorf("keys: secure database file: %w", err)
	}
	return nil
}

func isMemoryPath(path string) bool {
	return path == ":memory:" || strings.Contains(path, "mode=memory")
}

// secureFiles tightens SQLite sidecar permissions. Directory permissions keep
// these hashes private even on filesystems that ignore chmod.
func (s *Store) secureFiles() error {
	if isMemoryPath(s.path) {
		return nil
	}
	for _, path := range []string{s.path, s.path + "-wal", s.path + "-shm"} {
		if err := os.Chmod(path, 0600); err != nil && !errors.Is(err, os.ErrNotExist) {
			return fmt.Errorf("keys: secure database sidecar: %w", err)
		}
	}
	return nil
}

func (s *Store) migrate(ctx context.Context) error {
	statements := []string{
		`CREATE TABLE IF NOT EXISTS api_keys (
			id TEXT PRIMARY KEY,
			name TEXT NOT NULL,
			prefix TEXT NOT NULL,
			key_hash BLOB NOT NULL UNIQUE,
			role TEXT NOT NULL,
			rpm INTEGER NOT NULL,
			tpm INTEGER NOT NULL,
			monthly_token_budget INTEGER NOT NULL,
			created_at INTEGER NOT NULL,
			expires_at INTEGER NOT NULL DEFAULT 0,
			rotated_at INTEGER NOT NULL DEFAULT 0,
			revoked_at INTEGER NOT NULL DEFAULT 0
		)`,
		`CREATE TABLE IF NOT EXISTS usage_hourly (
			key_id TEXT NOT NULL REFERENCES api_keys(id) ON DELETE CASCADE,
			hour INTEGER NOT NULL,
			requests INTEGER NOT NULL DEFAULT 0,
			prompt_tokens INTEGER NOT NULL DEFAULT 0,
			completion_tokens INTEGER NOT NULL DEFAULT 0,
			total_tokens INTEGER NOT NULL DEFAULT 0,
			PRIMARY KEY (key_id, hour)
		) WITHOUT ROWID`,
		`CREATE INDEX IF NOT EXISTS usage_hourly_hour_idx ON usage_hourly(hour)`,
	}
	for _, stmt := range statements {
		if _, err := s.db.ExecContext(ctx, stmt); err != nil {
			return fmt.Errorf("keys: migrate database: %w", err)
		}
	}
	if _, err := s.db.ExecContext(ctx, fmt.Sprintf("PRAGMA user_version=%d", schemaVersion)); err != nil {
		return fmt.Errorf("keys: set schema version: %w", err)
	}
	return nil
}

// Close flushes and closes the database.
func (s *Store) Close() error {
	if s == nil || s.db == nil {
		return nil
	}
	_ = s.secureFiles()
	if err := s.db.Close(); err != nil {
		return fmt.Errorf("keys: close database: %w", err)
	}
	return nil
}

// Path returns the database path supplied to Open.
func (s *Store) Path() string { return s.path }

// Now returns the store clock in UTC.
func (s *Store) Now() time.Time { return s.now().UTC() }

// Version returns the current metadata generation.
func (s *Store) Version() uint64 { return s.version.Load() }

func (s *Store) timestamp(t time.Time) int64 {
	if t.IsZero() {
		return 0
	}
	return t.UTC().UnixNano()
}

func timestampTime(ts int64) time.Time {
	if ts == 0 {
		return time.Time{}
	}
	return time.Unix(0, ts).UTC()
}

func (s *Store) readEntropy(n int) ([]byte, error) {
	b := make([]byte, n)
	s.randMu.Lock()
	_, err := io.ReadFull(s.rand, b)
	s.randMu.Unlock()
	if err != nil {
		return nil, fmt.Errorf("keys: read entropy: %w", err)
	}
	return b, nil
}

func (s *Store) newID() (string, error) {
	b, err := s.readEntropy(12)
	if err != nil {
		return "", err
	}
	return "key_" + hex.EncodeToString(b), nil
}

func (s *Store) newSecret() (string, error) {
	s.randMu.Lock()
	defer s.randMu.Unlock()
	return GenerateSecret(s.rand)
}

func normalizeRole(role string) (string, error) {
	switch strings.ToLower(strings.TrimSpace(role)) {
	case "":
		return RoleTenant, nil
	case RoleAdmin:
		return RoleAdmin, nil
	case RoleTenant:
		return RoleTenant, nil
	case RoleService:
		return RoleService, nil
	default:
		return "", ErrInvalidRole
	}
}

// CreateKey mints a scoped credential. The plaintext secret is returned once
// and never stored.
func (s *Store) CreateKey(ctx context.Context, req CreateRequest) (Credential, error) {
	name := strings.TrimSpace(req.Name)
	if name == "" {
		return Credential{}, ErrInvalidName
	}
	role, err := normalizeRole(req.Role)
	if err != nil {
		return Credential{}, err
	}
	if req.RPM < 0 || req.TPM < 0 || req.MonthlyTokenBudget < 0 {
		return Credential{}, ErrInvalidLimit
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	id, err := s.newID()
	if err != nil {
		return Credential{}, err
	}
	secret, err := s.newSecret()
	if err != nil {
		return Credential{}, err
	}
	hash := HashSecret(secret)
	now := s.now().UTC()
	var expiresAt time.Time
	if !req.ExpiresAt.IsZero() {
		expiresAt = req.ExpiresAt.UTC()
	}
	key := Key{
		ID:                 id,
		Name:               name,
		Prefix:             MaskSecret(secret),
		Role:               role,
		RPM:                req.RPM,
		TPM:                req.TPM,
		MonthlyTokenBudget: req.MonthlyTokenBudget,
		CreatedAt:          now,
		ExpiresAt:          expiresAt,
		hash:               hash,
	}
	_, err = s.db.ExecContext(ctx, `INSERT INTO api_keys
		(id, name, prefix, key_hash, role, rpm, tpm, monthly_token_budget,
		 created_at, expires_at, rotated_at, revoked_at)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0)`,
		key.ID, key.Name, key.Prefix, hash[:], key.Role, key.RPM, key.TPM,
		key.MonthlyTokenBudget, s.timestamp(key.CreatedAt), s.timestamp(key.ExpiresAt))
	if err != nil {
		return Credential{}, fmt.Errorf("keys: create key: %w", err)
	}
	s.version.Add(1)
	_ = s.secureFiles()
	return Credential{Key: key, Secret: secret}, nil
}

const keyColumns = `id, name, prefix, key_hash, role, rpm, tpm,
	monthly_token_budget, created_at, expires_at, rotated_at, revoked_at`

type rowScanner interface {
	Scan(dest ...any) error
}

func scanKey(row rowScanner) (Key, error) {
	var (
		key                Key
		hash               []byte
		created, expires   int64
		rotated, revoked   int64
		monthlyTokenBudget int64
	)
	if err := row.Scan(
		&key.ID, &key.Name, &key.Prefix, &hash, &key.Role, &key.RPM, &key.TPM,
		&monthlyTokenBudget, &created, &expires, &rotated, &revoked,
	); err != nil {
		return Key{}, err
	}
	if len(hash) != hashSize {
		return Key{}, fmt.Errorf("keys: corrupt key hash length %d", len(hash))
	}
	copy(key.hash[:], hash)
	key.MonthlyTokenBudget = monthlyTokenBudget
	key.CreatedAt = timestampTime(created)
	key.ExpiresAt = timestampTime(expires)
	key.RotatedAt = timestampTime(rotated)
	key.RevokedAt = timestampTime(revoked)
	return key, nil
}

func (s *Store) queryKey(ctx context.Context, query string, args ...any) (Key, error) {
	key, err := scanKey(s.db.QueryRowContext(ctx, query, args...))
	if errors.Is(err, sql.ErrNoRows) {
		return Key{}, ErrKeyNotFound
	}
	if err != nil {
		return Key{}, fmt.Errorf("keys: load key: %w", err)
	}
	return key, nil
}

// GetKey returns one key by id.
func (s *Store) GetKey(ctx context.Context, id string) (Key, error) {
	if id == "" {
		return Key{}, ErrInvalidKeyID
	}
	return s.queryKey(ctx, `SELECT `+keyColumns+` FROM api_keys WHERE id = ?`, id)
}

// ListKeys returns every key, including revoked keys, ordered by creation.
func (s *Store) ListKeys(ctx context.Context) ([]Key, error) {
	rows, err := s.db.QueryContext(ctx, `SELECT `+keyColumns+` FROM api_keys ORDER BY created_at, id`)
	if err != nil {
		return nil, fmt.Errorf("keys: list keys: %w", err)
	}
	defer rows.Close()
	var keys []Key
	for rows.Next() {
		key, err := scanKey(rows)
		if err != nil {
			return nil, fmt.Errorf("keys: scan key: %w", err)
		}
		keys = append(keys, key)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("keys: list keys: %w", err)
	}
	return keys, nil
}

// RevokeKey marks a key revoked. It is idempotent.
func (s *Store) RevokeKey(ctx context.Context, id string) error {
	if id == "" {
		return ErrInvalidKeyID
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	res, err := s.db.ExecContext(ctx,
		`UPDATE api_keys SET revoked_at = ? WHERE id = ? AND revoked_at = 0`,
		s.timestamp(s.now().UTC()), id)
	if err != nil {
		return fmt.Errorf("keys: revoke key: %w", err)
	}
	affected, err := res.RowsAffected()
	if err != nil {
		return fmt.Errorf("keys: revoke key: %w", err)
	}
	if affected > 0 {
		s.version.Add(1)
		_ = s.secureFiles()
		return nil
	}
	if _, err := s.GetKey(ctx, id); err != nil {
		return err
	}
	return nil
}

// RotateKey replaces a key's secret while preserving its id, metadata, and
// usage history. Revoked keys cannot be rotated.
func (s *Store) RotateKey(ctx context.Context, id string) (Credential, error) {
	if id == "" {
		return Credential{}, ErrInvalidKeyID
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	key, err := s.GetKey(ctx, id)
	if err != nil {
		return Credential{}, err
	}
	if key.Revoked() {
		return Credential{}, ErrKeyRevoked
	}
	secret, err := s.newSecret()
	if err != nil {
		return Credential{}, err
	}
	hash := HashSecret(secret)
	now := s.now().UTC()
	res, err := s.db.ExecContext(ctx,
		`UPDATE api_keys SET key_hash = ?, prefix = ?, rotated_at = ?
		 WHERE id = ? AND revoked_at = 0`,
		hash[:], MaskSecret(secret), s.timestamp(now), id)
	if err != nil {
		return Credential{}, fmt.Errorf("keys: rotate key: %w", err)
	}
	affected, err := res.RowsAffected()
	if err != nil {
		return Credential{}, fmt.Errorf("keys: rotate key: %w", err)
	}
	if affected == 0 {
		return Credential{}, ErrKeyRevoked
	}
	key.Prefix = MaskSecret(secret)
	key.hash = hash
	key.RotatedAt = now
	s.version.Add(1)
	_ = s.secureFiles()
	return Credential{Key: key, Secret: secret}, nil
}

func hourStart(t time.Time) time.Time {
	return t.UTC().Truncate(time.Hour)
}

func monthStart(t time.Time) time.Time {
	t = t.UTC()
	return time.Date(t.Year(), t.Month(), 1, 0, 0, 0, 0, time.UTC)
}

// RecordUsage adds counters to the key's hourly ledger. The write is a single
// atomic upsert inside SQLite's WAL.
func (s *Store) RecordUsage(ctx context.Context, keyID string, at time.Time, usage Usage) error {
	if keyID == "" {
		return ErrInvalidKeyID
	}
	usage = usage.Normalized()
	if err := usage.Validate(); err != nil {
		return err
	}
	if at.IsZero() {
		at = s.now()
	}
	_, err := s.db.ExecContext(ctx, `INSERT INTO usage_hourly
		(key_id, hour, requests, prompt_tokens, completion_tokens, total_tokens)
		VALUES (?, ?, ?, ?, ?, ?)
		ON CONFLICT(key_id, hour) DO UPDATE SET
			requests = requests + excluded.requests,
			prompt_tokens = prompt_tokens + excluded.prompt_tokens,
			completion_tokens = completion_tokens + excluded.completion_tokens,
			total_tokens = total_tokens + excluded.total_tokens`,
		keyID, hourStart(at).Unix(), usage.Requests, usage.PromptTokens,
		usage.CompletionTokens, usage.TotalTokens)
	if err != nil {
		return fmt.Errorf("keys: record usage: %w", err)
	}
	_ = s.secureFiles()
	return nil
}

const usageSum = `COALESCE(SUM(requests), 0),
	COALESCE(SUM(prompt_tokens), 0),
	COALESCE(SUM(completion_tokens), 0),
	COALESCE(SUM(total_tokens), 0)`

// UsageForMonth returns the persisted usage for the UTC month containing
// month. Unknown keys return zero usage.
func (s *Store) UsageForMonth(ctx context.Context, keyID string, month time.Time) (Usage, error) {
	if keyID == "" {
		return Usage{}, ErrInvalidKeyID
	}
	start := monthStart(month)
	end := start.AddDate(0, 1, 0)
	var usage Usage
	err := s.db.QueryRowContext(ctx, `SELECT `+usageSum+`
		FROM usage_hourly WHERE key_id = ? AND hour >= ? AND hour < ?`,
		keyID, start.Unix(), end.Unix()).Scan(
		&usage.Requests, &usage.PromptTokens, &usage.CompletionTokens, &usage.TotalTokens)
	if err != nil {
		return Usage{}, fmt.Errorf("keys: read monthly usage: %w", err)
	}
	return usage.Normalized(), nil
}
