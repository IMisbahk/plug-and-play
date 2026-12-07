package keys

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestOpenCreatesPrivateWALDatabase(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "state")
	path := filepath.Join(dir, "keys.db")
	store, err := Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer store.Close()

	dirInfo, err := os.Stat(dir)
	if err != nil {
		t.Fatalf("stat dir: %v", err)
	}
	if got := dirInfo.Mode().Perm(); got != 0700 {
		t.Errorf("directory mode = %#o, want 0700", got)
	}
	fileInfo, err := os.Stat(path)
	if err != nil {
		t.Fatalf("stat db: %v", err)
	}
	if got := fileInfo.Mode().Perm(); got != 0600 {
		t.Errorf("database mode = %#o, want 0600", got)
	}

	var journal string
	if err := store.db.QueryRowContext(t.Context(), "PRAGMA journal_mode").Scan(&journal); err != nil {
		t.Fatalf("journal_mode: %v", err)
	}
	if strings.ToLower(journal) != "wal" {
		t.Errorf("journal_mode = %q, want wal", journal)
	}
}

func TestCreateGetListAndRevoke(t *testing.T) {
	store, clock := openTestStore(t)
	ctx := context.Background()

	first := mustCreate(t, store, CreateRequest{
		Name:               "  build bot  ",
		Role:               RoleService,
		RPM:                120,
		TPM:                50000,
		MonthlyTokenBudget: 2_000_000,
		ExpiresAt:          clock.Now().Add(24 * time.Hour),
	})
	if first.Key.ID == "" || !strings.HasPrefix(first.Key.ID, "key_") {
		t.Fatalf("unexpected key id %q", first.Key.ID)
	}
	if !strings.HasPrefix(first.Secret, SecretPrefix) {
		t.Fatalf("secret does not have %q prefix", SecretPrefix)
	}
	if first.Key.Prefix != MaskSecret(first.Secret) {
		t.Errorf("prefix = %q, want masked secret", first.Key.Prefix)
	}
	if first.Key.Name != "build bot" {
		t.Errorf("name = %q, want trimmed name", first.Key.Name)
	}
	if first.Key.Role != RoleService {
		t.Errorf("role = %q, want %q", first.Key.Role, RoleService)
	}
	if first.Key.hash != HashSecret(first.Secret) {
		t.Errorf("stored hash does not match generated secret")
	}

	second := mustCreate(t, store, CreateRequest{Name: "default tenant"})
	if second.Key.Role != RoleTenant {
		t.Errorf("default role = %q, want %q", second.Key.Role, RoleTenant)
	}
	if first.Secret == second.Secret {
		t.Errorf("generated duplicate secrets")
	}

	got, err := store.GetKey(ctx, first.Key.ID)
	if err != nil {
		t.Fatalf("GetKey: %v", err)
	}
	if got.ID != first.Key.ID || got.Name != first.Key.Name || got.hash != first.Key.hash {
		t.Errorf("GetKey mismatch: %+v", got)
	}
	if got.Revoked() || !got.Active(clock.Now()) {
		t.Errorf("new key should be active")
	}

	keys, err := store.ListKeys(ctx)
	if err != nil {
		t.Fatalf("ListKeys: %v", err)
	}
	if len(keys) != 2 {
		t.Fatalf("ListKeys length = %d, want 2", len(keys))
	}

	if err := store.RevokeKey(ctx, first.Key.ID); err != nil {
		t.Fatalf("RevokeKey: %v", err)
	}
	got, err = store.GetKey(ctx, first.Key.ID)
	if err != nil {
		t.Fatalf("GetKey after revoke: %v", err)
	}
	if !got.Revoked() || got.Active(clock.Now()) {
		t.Errorf("revoked key should be inactive")
	}
	if !got.RevokedAt.Equal(clock.Now()) {
		t.Errorf("revoked_at = %v, want %v", got.RevokedAt, clock.Now())
	}
	if err := store.RevokeKey(ctx, first.Key.ID); err != nil {
		t.Errorf("idempotent revoke: %v", err)
	}
	if err := store.RevokeKey(ctx, "key_missing"); !errors.Is(err, ErrKeyNotFound) {
		t.Errorf("revoke missing error = %v, want ErrKeyNotFound", err)
	}
}

func TestCreateRejectsInvalidInput(t *testing.T) {
	store, _ := openTestStore(t)
	ctx := context.Background()

	cases := []struct {
		name string
		req  CreateRequest
		want error
	}{
		{"empty name", CreateRequest{Name: "  "}, ErrInvalidName},
		{"bad role", CreateRequest{Name: "x", Role: "root"}, ErrInvalidRole},
		{"negative rpm", CreateRequest{Name: "x", RPM: -1}, ErrInvalidLimit},
		{"negative tpm", CreateRequest{Name: "x", TPM: -1}, ErrInvalidLimit},
		{"negative budget", CreateRequest{Name: "x", MonthlyTokenBudget: -1}, ErrInvalidLimit},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := store.CreateKey(ctx, tc.req); !errors.Is(err, tc.want) {
				t.Fatalf("error = %v, want %v", err, tc.want)
			}
		})
	}
}

func TestRotateKeyInvalidatesOldSecret(t *testing.T) {
	store, clock := openTestStore(t)
	ctx := context.Background()
	created := mustCreate(t, store, CreateRequest{Name: "rotate me", RPM: 5, TPM: 1000})

	clock.Advance(time.Minute)
	rotated, err := store.RotateKey(ctx, created.Key.ID)
	if err != nil {
		t.Fatalf("RotateKey: %v", err)
	}
	if rotated.Secret == created.Secret {
		t.Fatalf("rotation reused the old secret")
	}
	if rotated.Key.ID != created.Key.ID {
		t.Errorf("rotation changed key id")
	}
	if rotated.Key.hash != HashSecret(rotated.Secret) {
		t.Errorf("rotated hash mismatch")
	}
	if !rotated.Key.RotatedAt.Equal(clock.Now()) {
		t.Errorf("rotated_at = %v, want %v", rotated.Key.RotatedAt, clock.Now())
	}
	if rotated.Key.RPM != 5 || rotated.Key.TPM != 1000 {
		t.Errorf("rotation changed limits: %+v", rotated.Key)
	}

	old, err := store.GetKey(ctx, created.Key.ID)
	if err != nil {
		t.Fatalf("GetKey: %v", err)
	}
	if old.hash == created.Key.hash {
		t.Errorf("old hash still present after rotation")
	}

	if err := store.RevokeKey(ctx, created.Key.ID); err != nil {
		t.Fatalf("RevokeKey: %v", err)
	}
	if _, err := store.RotateKey(ctx, created.Key.ID); !errors.Is(err, ErrKeyRevoked) {
		t.Errorf("rotate revoked error = %v, want ErrKeyRevoked", err)
	}
	if _, err := store.RotateKey(ctx, "key_missing"); !errors.Is(err, ErrKeyNotFound) {
		t.Errorf("rotate missing error = %v, want ErrKeyNotFound", err)
	}
}

func TestUsageHourlyLedgerAndMonthlyTotals(t *testing.T) {
	store, _ := openTestStore(t)
	ctx := context.Background()
	cred := mustCreate(t, store, CreateRequest{Name: "usage"})
	jan := time.Date(2026, 1, 15, 10, 10, 0, 0, time.UTC)

	if err := store.RecordUsage(ctx, cred.Key.ID, jan, Usage{Requests: 1, PromptTokens: 10, CompletionTokens: 5}); err != nil {
		t.Fatalf("RecordUsage first: %v", err)
	}
	// Same hour must upsert into the same ledger row.
	if err := store.RecordUsage(ctx, cred.Key.ID, jan.Add(20*time.Minute), Usage{Requests: 1, TotalTokens: 20}); err != nil {
		t.Fatalf("RecordUsage second: %v", err)
	}
	if err := store.RecordUsage(ctx, cred.Key.ID, jan.Add(2*time.Hour), Usage{Requests: 2, PromptTokens: 4, CompletionTokens: 1}); err != nil {
		t.Fatalf("RecordUsage third: %v", err)
	}
	// Next month must not leak into January.
	if err := store.RecordUsage(ctx, cred.Key.ID, time.Date(2026, 2, 2, 9, 0, 0, 0, time.UTC), Usage{Requests: 7, TotalTokens: 700}); err != nil {
		t.Fatalf("RecordUsage february: %v", err)
	}

	var rows int
	if err := store.db.QueryRowContext(ctx, `SELECT COUNT(*) FROM usage_hourly WHERE key_id = ?`, cred.Key.ID).Scan(&rows); err != nil {
		t.Fatalf("count rows: %v", err)
	}
	if rows != 3 {
		t.Errorf("hourly rows = %d, want 3", rows)
	}

	got, err := store.UsageForMonth(ctx, cred.Key.ID, jan)
	if err != nil {
		t.Fatalf("UsageForMonth: %v", err)
	}
	want := Usage{Requests: 4, PromptTokens: 14, CompletionTokens: 6, TotalTokens: 40}
	if got != want {
		t.Errorf("January usage = %+v, want %+v", got, want)
	}
	feb, err := store.UsageForMonth(ctx, cred.Key.ID, time.Date(2026, 2, 28, 0, 0, 0, 0, time.UTC))
	if err != nil {
		t.Fatalf("UsageForMonth feb: %v", err)
	}
	if feb.TotalTokens != 700 || feb.Requests != 7 {
		t.Errorf("February usage = %+v", feb)
	}
	empty, err := store.UsageForMonth(ctx, cred.Key.ID, time.Date(2026, 3, 1, 0, 0, 0, 0, time.UTC))
	if err != nil {
		t.Fatalf("UsageForMonth empty: %v", err)
	}
	if empty != (Usage{}) {
		t.Errorf("empty month usage = %+v", empty)
	}

	if err := store.RecordUsage(ctx, cred.Key.ID, jan, Usage{PromptTokens: -1}); !errors.Is(err, ErrInvalidUsage) {
		t.Errorf("negative usage error = %v, want ErrInvalidUsage", err)
	}
	if err := store.RecordUsage(ctx, "key_missing", jan, Usage{Requests: 1}); err == nil {
		t.Errorf("usage for missing key should fail foreign key")
	}
}

func TestStorePersistsAcrossReopen(t *testing.T) {
	clock := newFakeClock(time.Date(2026, 1, 15, 12, 0, 0, 0, time.UTC))
	path := filepath.Join(t.TempDir(), "keys.db")
	ctx := context.Background()
	store, err := Open(path, WithClock(clock.Now))
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	cred := mustCreate(t, store, CreateRequest{Name: "persistent", MonthlyTokenBudget: 1000})
	if err := store.RecordUsage(ctx, cred.Key.ID, clock.Now(), Usage{Requests: 1, TotalTokens: 250}); err != nil {
		t.Fatalf("RecordUsage: %v", err)
	}
	if err := store.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	reopened, err := Open(path, WithClock(clock.Now))
	if err != nil {
		t.Fatalf("reopen: %v", err)
	}
	defer reopened.Close()
	got, err := reopened.GetKey(ctx, cred.Key.ID)
	if err != nil {
		t.Fatalf("GetKey after reopen: %v", err)
	}
	if got.Name != "persistent" || got.hash != HashSecret(cred.Secret) {
		t.Errorf("reopened key mismatch: %+v", got)
	}
	usage, err := reopened.UsageForMonth(ctx, cred.Key.ID, clock.Now())
	if err != nil {
		t.Fatalf("UsageForMonth after reopen: %v", err)
	}
	if usage.TotalTokens != 250 || usage.Requests != 1 {
		t.Errorf("reopened usage = %+v", usage)
	}
}

func TestSecretsAreNotPersistedOrPrinted(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "keys.db")
	store, err := Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	cred := mustCreate(t, store, CreateRequest{Name: "secret hygiene"})
	secretBytes := []byte(cred.Secret)

	if strings.Contains(fmt.Sprint(cred), cred.Secret) {
		t.Errorf("Credential fmt output leaked the secret")
	}
	if strings.Contains(fmt.Sprintf("%#v", cred), cred.Secret) {
		t.Errorf("Credential GoString output leaked the secret")
	}
	encoded, err := json.Marshal(cred.Key)
	if err != nil {
		t.Fatalf("marshal key: %v", err)
	}
	if bytes.Contains(encoded, secretBytes) || bytes.Contains(encoded, []byte("hash")) {
		t.Errorf("key JSON leaked secret or hash: %s", encoded)
	}

	if _, err := store.db.ExecContext(t.Context(), "PRAGMA wal_checkpoint(FULL)"); err != nil {
		t.Fatalf("checkpoint: %v", err)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read database: %v", err)
	}
	if bytes.Contains(raw, secretBytes) {
		t.Errorf("plaintext secret found in database file")
	}
	var stored []byte
	if err := store.db.QueryRowContext(t.Context(), `SELECT key_hash FROM api_keys WHERE id = ?`, cred.Key.ID).Scan(&stored); err != nil {
		t.Fatalf("read hash: %v", err)
	}
	if !bytes.Equal(stored, cred.Key.hash[:]) {
		t.Errorf("stored hash does not match")
	}
	if err := store.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
}

func TestKeyActiveExpiryBoundaries(t *testing.T) {
	now := time.Date(2026, 1, 15, 12, 0, 0, 0, time.UTC)
	key := Key{ExpiresAt: now}
	if key.Active(now.Add(-time.Nanosecond)) != true {
		t.Errorf("key should be active before expiry")
	}
	if key.Active(now) {
		t.Errorf("key should be expired at the expiry instant")
	}
	key.ExpiresAt = time.Time{}
	if !key.Active(now) {
		t.Errorf("zero expiry should never expire")
	}
	key.RevokedAt = now.Add(-time.Second)
	if key.Active(now) || !key.Revoked() {
		t.Errorf("revoked key should be inactive")
	}
}

func TestOpenRejectsEmptyPath(t *testing.T) {
	if _, err := Open("  "); !errors.Is(err, ErrInvalidDatabase) {
		t.Fatalf("error = %v, want ErrInvalidDatabase", err)
	}
	var store *Store
	if err := store.Close(); err != nil {
		t.Fatalf("nil Close: %v", err)
	}
}

func TestMemoryDatabaseCreate(t *testing.T) {
	store, err := Open(":memory:")
	if err != nil {
		t.Fatalf("Open memory: %v", err)
	}
	defer store.Close()
	cred := mustCreate(t, store, CreateRequest{Name: "mem", Role: " Admin "})
	if cred.Key.Role != RoleAdmin {
		t.Fatalf("role = %q, want %q", cred.Key.Role, RoleAdmin)
	}
	if !cred.Key.ExpiresAt.IsZero() {
		t.Fatalf("zero expiry stored as %v", cred.Key.ExpiresAt)
	}
	got, err := store.GetKey(t.Context(), cred.Key.ID)
	if err != nil {
		t.Fatalf("GetKey: %v", err)
	}
	if got.hash != HashSecret(cred.Secret) || got.Role != RoleAdmin {
		t.Fatalf("reloaded key = %+v", got)
	}
}

func TestExpiryStoredAsUTCInstant(t *testing.T) {
	store, _ := openTestStore(t)
	loc := time.FixedZone("EST", -5*3600)
	expires := time.Date(2026, 6, 1, 0, 0, 0, 0, loc)
	cred := mustCreate(t, store, CreateRequest{Name: "zoned", ExpiresAt: expires})
	if !cred.Key.ExpiresAt.Equal(expires) {
		t.Fatalf("expires = %v, want instant %v", cred.Key.ExpiresAt, expires.UTC())
	}
	if cred.Key.ExpiresAt.Location() != time.UTC {
		t.Fatalf("expires location = %v, want UTC", cred.Key.ExpiresAt.Location())
	}
}

func TestCredentialFormattingRedactsSecret(t *testing.T) {
	store, _ := openTestStore(t)
	cred := mustCreate(t, store, CreateRequest{Name: "redact"})
	for _, formatted := range []string{
		fmt.Sprint(cred),
		fmt.Sprintf("%v", cred),
		fmt.Sprintf("%+v", cred),
		fmt.Sprintf("%#v", cred),
		fmt.Sprintf("%q", cred),
		fmt.Sprintf("%s", cred),
	} {
		body := strings.TrimPrefix(cred.Secret, SecretPrefix)
		if strings.Contains(formatted, cred.Secret) || strings.Contains(formatted, body) {
			t.Errorf("format leaked secret material: %s", formatted)
		}
	}
	encoded, err := json.Marshal(cred)
	if err != nil {
		t.Fatalf("marshal credential: %v", err)
	}
	if !bytes.Contains(encoded, []byte(cred.Secret)) {
		t.Fatalf("one-time credential JSON should include the secret for the operator")
	}
}

func TestSidecarPermissionsAfterWrite(t *testing.T) {
	store, _ := openTestStore(t)
	_ = mustCreate(t, store, CreateRequest{Name: "perms"})
	sawWAL := false
	for _, suffix := range []string{"", "-wal", "-shm"} {
		path := store.Path() + suffix
		info, err := os.Stat(path)
		if err != nil {
			if errors.Is(err, os.ErrNotExist) && suffix != "" {
				continue
			}
			t.Fatalf("stat %s: %v", path, err)
		}
		if suffix == "-wal" {
			sawWAL = true
		}
		if got := info.Mode().Perm(); got != 0600 {
			t.Errorf("%s mode = %#o, want 0600", path, got)
		}
	}
	if !sawWAL {
		t.Fatal("WAL sidecar was not created")
	}
}

func TestUsageDoesNotBumpVersion(t *testing.T) {
	store, clock := openTestStore(t)
	cred := mustCreate(t, store, CreateRequest{Name: "version"})
	before := store.Version()
	if err := store.RecordUsage(t.Context(), cred.Key.ID, clock.Now(), Usage{Requests: 1, TotalTokens: 3}); err != nil {
		t.Fatalf("RecordUsage: %v", err)
	}
	if store.Version() != before {
		t.Fatalf("version = %d, want %d", store.Version(), before)
	}
	if _, err := store.GetKey(t.Context(), ""); !errors.Is(err, ErrInvalidKeyID) {
		t.Fatalf("empty id error = %v", err)
	}
}

func TestClosedStoreErrorsOmitSecrets(t *testing.T) {
	path := filepath.Join(t.TempDir(), "keys.db")
	store, err := Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	if err := store.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	_, err = store.CreateKey(t.Context(), CreateRequest{Name: "closed"})
	if err == nil {
		t.Fatal("CreateKey on closed store should fail")
	}
	if strings.Contains(err.Error(), SecretPrefix) {
		t.Fatalf("error leaked secret prefix: %v", err)
	}
}

func TestConcurrentCreate(t *testing.T) {
	store, _ := openTestStore(t)
	const n = 8
	var wg sync.WaitGroup
	ids := make(chan string, n)
	errs := make(chan error, n)
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			cred, err := store.CreateKey(t.Context(), CreateRequest{Name: fmt.Sprintf("c%d", i)})
			if err != nil {
				errs <- err
				return
			}
			ids <- cred.Key.ID
		}(i)
	}
	wg.Wait()
	close(ids)
	close(errs)
	for err := range errs {
		t.Error(err)
	}
	seen := map[string]bool{}
	for id := range ids {
		if seen[id] {
			t.Errorf("duplicate id %s", id)
		}
		seen[id] = true
	}
	if len(seen) != n {
		t.Fatalf("created %d keys, want %d", len(seen), n)
	}
}
