package hw

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strings"
	"sync"
	"time"
)

// fakeRunner records and responds to external command invocations.
type fakeRunner struct {
	mu    sync.Mutex
	calls []string
	fn    func(name string, args []string) ([]byte, error)
}

func (f *fakeRunner) Run(ctx context.Context, name string, args ...string) ([]byte, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	f.mu.Lock()
	f.calls = append(f.calls, name+" "+strings.Join(args, " "))
	f.mu.Unlock()
	if f.fn == nil {
		return nil, fmt.Errorf("fake runner: unexpected command %q", name)
	}
	return f.fn(name, args)
}

func (f *fakeRunner) callCount(name string) int {
	f.mu.Lock()
	defer f.mu.Unlock()
	n := 0
	for _, call := range f.calls {
		if strings.HasPrefix(call, name+" ") || call == name {
			n++
		}
	}
	return n
}

// fakeFS supplies deterministic files and statfs results.
type fakeFS struct {
	files  map[string][]byte
	statfs map[string][3]uint64
}

func (f *fakeFS) ReadFile(name string) ([]byte, error) {
	if f != nil {
		if b, ok := f.files[name]; ok {
			return b, nil
		}
	}
	return nil, os.ErrNotExist
}

func (f *fakeFS) Statfs(path string) (total, free, available uint64, err error) {
	if f != nil {
		if v, ok := f.statfs[path]; ok {
			return v[0], v[1], v[2], nil
		}
	}
	return 0, 0, 0, os.ErrNotExist
}

func lookPathSet(names ...string) func(string) (string, error) {
	set := make(map[string]bool, len(names))
	for _, n := range names {
		set[n] = true
	}
	return func(name string) (string, error) {
		if set[name] {
			return "/usr/bin/" + name, nil
		}
		return "", errors.New("exec: executable file not found in $PATH")
	}
}

func testOptions(goos, goarch string, runner *fakeRunner, fsys FileSystem, present ...string) Options {
	return Options{
		GOOS:      goos,
		GOARCH:    goarch,
		NumCPU:    16,
		Runner:    runner,
		FS:        fsys,
		LookPath:  lookPathSet(present...),
		Getenv:    func(string) string { return "" },
		Now:       func() time.Time { return time.Unix(1700000000, 0).UTC() },
		DiskPaths: []string{"/data"},
	}
}

func linuxCPUInfo(model string, sockets, coresPerSocket, threadsPerCore int) []byte {
	var b strings.Builder
	n := 0
	for s := 0; s < sockets; s++ {
		for c := 0; c < coresPerSocket; c++ {
			for t := 0; t < threadsPerCore; t++ {
				fmt.Fprintf(&b, "processor\t: %d\n", n)
				fmt.Fprintf(&b, "model name\t: %s\n", model)
				fmt.Fprintf(&b, "physical id\t: %d\n", s)
				fmt.Fprintf(&b, "core id\t\t: %d\n", c)
				fmt.Fprintf(&b, "cpu cores\t: %d\n", coresPerSocket)
				b.WriteString("cpu MHz\t\t: 4200.000\n\n")
				n++
			}
		}
	}
	return []byte(b.String())
}

func linuxMemInfo(totalKB, freeKB, availableKB, swapKB uint64) []byte {
	return []byte(fmt.Sprintf(
		"MemTotal:       %d kB\nMemFree:        %d kB\nMemAvailable:   %d kB\nBuffers:        1024 kB\nCached:         2048 kB\nSwapTotal:      %d kB\nSwapFree:       %d kB\n",
		totalKB, freeKB, availableKB, swapKB, swapKB,
	))
}

func linuxHostFS() *fakeFS {
	return &fakeFS{
		files: map[string][]byte{
			"/proc/cpuinfo":              linuxCPUInfo("AMD Ryzen 9 7950X 16-Core Processor", 1, 8, 2),
			"/proc/meminfo":              linuxMemInfo(64*1024*1024, 32*1024*1024, 48*1024*1024, 8*1024*1024),
			"/proc/sys/kernel/osrelease": []byte("6.8.0-test\n"),
			"/etc/os-release":            []byte("NAME=\"Ubuntu\"\nPRETTY_NAME=\"Ubuntu 24.04 LTS\"\n"),
		},
		statfs: map[string][3]uint64{
			"/data": {2 * 1 << 40, 1 * 1 << 40, 900 << 30},
		},
	}
}

func nvidiaCSV(rows ...string) []byte {
	return []byte(strings.Join(rows, "\n") + "\n")
}

func darwinRunner(values map[string]string, vmstat string) *fakeRunner {
	return &fakeRunner{fn: func(name string, args []string) ([]byte, error) {
		switch name {
		case "sysctl":
			if len(args) == 2 && args[0] == "-n" {
				if v, ok := values[args[1]]; ok {
					return []byte(v + "\n"), nil
				}
				return nil, fmt.Errorf("unknown sysctl %s", args[1])
			}
		case "vm_stat":
			return []byte(vmstat), nil
		}
		return nil, fmt.Errorf("unexpected command %s %v", name, args)
	}}
}

const darwinVMStat = `Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               100000.
Pages active:                             400000.
Pages inactive:                           200000.
Pages speculative:                         50000.
Pages wired down:                         150000.
`
