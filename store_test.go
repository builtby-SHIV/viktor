package main

import (
	"bufio"
	"errors"
	"fmt"
	"maps"
	"math"
	"math/rand"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
)

func open(t testing.TB, dir string, dim int) *store {
	t.Helper()
	s, err := openStore(dir, dim)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { s.close() })
	return s
}

func must(t testing.TB, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

// contents returns every item, after checking that positions agree.
func contents(t testing.TB, s *store) map[string]string {
	t.Helper()
	if len(s.vect.pos) != len(s.vect.ids) || len(s.vect.vector) != len(s.vect.ids)*s.vect.dim {
		t.Fatalf("out of step: %d texts, %d positions, %d floats", len(s.vect.ids), len(s.vect.pos), len(s.vect.vector))
	}
	out := map[string]string{}
	for i, text := range s.vect.ids {
		if s.vect.pos[text] != i*s.vect.dim {
			t.Fatalf("%q is at %d, but positions says %d", text, i*s.vect.dim, s.vect.pos[text])
		}
		out[text] = fmt.Sprint(s.vect.vector[i*s.vect.dim : (i+1)*s.vect.dim])
	}
	return out
}

func TestSearch(t *testing.T) {
	s := open(t, t.TempDir(), 2)
	must(t, s.upsert("dog", []float32{.9, .1}))
	must(t, s.upsert("car", []float32{.1, .9}))
	query := []float32{8, 2} // not length 1: scores must still be at most 1
	got, err := s.search(query)
	must(t, err)
	if len(got) != 2 || got[0].id != "dog" || got[1].id != "car" || got[0].score < .99 || got[0].score > 1.0001 {
		t.Fatalf("got %v %v", got[0], got[1])
	}
	if query[0] != 8 {
		t.Fatal("search changed the caller's query")
	}
}

func TestInvalidInput(t *testing.T) {
	s := open(t, t.TempDir(), 2)
	for name, err := range map[string]error{
		"wrong size":   s.upsert("a", []float32{1}),
		"zeros":        s.upsert("a", []float32{0, 0}),
		"too large":    s.upsert("a", []float32{1e30, 0}),
		"not a number": s.upsert("a", []float32{float32(math.NaN()), 0}),
		"empty text":   s.upsert("", []float32{1, 0}),
		"huge text":    s.upsert(strings.Repeat("a", maxText+1), []float32{1, 0}),
	} {
		if !errors.Is(err, errInvalid) {
			t.Errorf("%s: got %v", name, err)
		}
	}
	if s.len() != 0 || s.walSize != 0 {
		t.Fatal("invalid input was stored")
	}
}

func TestAPI(t *testing.T) {
	fake := map[string][]float32{"dog": {.9, .1}, "car": {.1, .9}, "truck": {.2, .9}, "puppy": {.8, .2}}
	h := routes(&api{open(t, t.TempDir(), 2), func(text string) ([]float32, error) {
		if v, ok := fake[text]; ok {
			return slices.Clone(v), nil
		}
		return nil, errors.New("model is offline")
	}})
	for _, step := range []struct {
		path, body string
		status     int
		want       string
	}{
		{"/upsert", `{"text":"dog"}`, 200, `"ok":true`},
		{"/upsert", `{"text":"car"}`, 200, `"ok":true`},
		{"/replace", `{"old_text":"car","new_text":"truck"}`, 200, `"ok":true`},
		{"/search", `{"text":"puppy"}`, 200, `{"results":[{"text":"dog"`},
		{"/delete", `{"text":"dog"}`, 200, `"deleted":true`},
		{"/delete", `{"text":"dog"}`, 200, `"deleted":false`},
		{"/search", `{"text":"puppy"}`, 200, `{"results":[{"text":"truck"`},
		{"/upsert", `{"text":""}`, 400, "invalid input"},
		{"/upsert", `{"txt":"dog"}`, 400, "bad JSON"},
		{"/upsert", `{"text":"unknown"}`, 502, "model is offline"},
	} {
		w := httptest.NewRecorder()
		h.ServeHTTP(w, httptest.NewRequest("POST", step.path, strings.NewReader(step.body)))
		if w.Code != step.status || !strings.Contains(w.Body.String(), step.want) {
			t.Fatalf("%s %s: got %d %s", step.path, step.body, w.Code, w.Body)
		}
	}
}

// Random changes, with cleanups and restarts, must always match a plain map.
func TestRandomChangesSurviveRestart(t *testing.T) {
	r := rand.New(rand.NewSource(2))
	dir := t.TempDir()
	s := open(t, dir, 3)
	s.minWAL = 1000
	want := map[string]string{}
	stored := func(v []float32) string { return fmt.Sprint(normalize(slices.Clone(v))) }
	for i := range 2000 {
		a, b := strconv.Itoa(r.Intn(40)), strconv.Itoa(r.Intn(40))
		v := randomVector(r, 3)
		saved := stored(v) // before the write, because add normalizes v itself
		switch r.Intn(4) {
		case 0, 1:
			must(t, s.upsert(a, v))
			want[a] = saved
		case 2:
			must(t, s.replace(a, b, v))
			delete(want, a)
			want[b] = saved
		case 3:
			_, existed := want[a]
			deleted, err := s.delete(a)
			must(t, err)
			if deleted != existed {
				t.Fatalf("delete returned %v, want %v", deleted, existed)
			}
			delete(want, a)
		}
		if i%50 == 0 {
			must(t, s.close())
			s = open(t, dir, 3)
			s.minWAL = 1000
		}
		if got := contents(t, s); !maps.Equal(got, want) {
			t.Fatalf("step %d: got %v, want %v", i, got, want)
		}
	}
	if s.snapshotSize == 0 {
		t.Fatal("cleanup never ran")
	}
}

// A crash after the rename but before the WAL is emptied replays old changes
// over the new snapshot. The items must come out the same.
func TestCrashBetweenRenameAndEmptyingWAL(t *testing.T) {
	dir := t.TempDir()
	s := open(t, dir, 2)
	must(t, s.upsert("a", []float32{1, 0}))
	must(t, s.replace("a", "b", []float32{0, 1}))
	must(t, s.upsert("a", []float32{1, 1}))
	must(t, s.upsert("c", []float32{1, 2}))
	_, err := s.delete("c")
	must(t, err)
	want := contents(t, s)
	wal, err := os.ReadFile(s.path(walName))
	must(t, err)
	must(t, s.cleanup())
	must(t, s.close())
	must(t, os.WriteFile(filepath.Join(dir, walName), wal, 0o644))
	if got := contents(t, open(t, dir, 2)); !maps.Equal(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
}

// Cut the WAL at every possible byte: only the cut record may be lost.
func TestHalfWrittenRecord(t *testing.T) {
	dir := t.TempDir()
	s := open(t, dir, 2)
	ends := []int64{0}
	for i := range 4 {
		must(t, s.upsert(strconv.Itoa(i), []float32{1, float32(i)}))
		ends = append(ends, s.walSize)
	}
	must(t, s.close())
	path := filepath.Join(dir, walName)
	wal, err := os.ReadFile(path)
	must(t, err)

	for cut := range len(wal) + 1 {
		complete := 0
		for complete+1 < len(ends) && ends[complete+1] <= int64(cut) {
			complete++
		}
		// The rest may be missing, or reserved on disk but still zeros.
		for _, tail := range []int{0, len(wal) - cut} {
			if tail > 0 && cut < int(ends[3]) {
				continue
			}
			must(t, os.WriteFile(path, append(slices.Clone(wal[:cut]), make([]byte, tail)...), 0o644))
			s := open(t, dir, 2)
			if s.len() != complete {
				t.Fatalf("cut at %d, %d zeros: %d items, want %d", cut, tail, s.len(), complete)
			}
			must(t, s.upsert("after", []float32{1, 0}))
			must(t, s.close())
			s = open(t, dir, 2)
			if s.len() != complete+1 {
				t.Fatalf("cut at %d: write after recovery was lost", cut)
			}
			must(t, s.close())
		}
	}
}

// Damage that a crash can't explain must be reported, not silently dropped.
func TestDamageIsReported(t *testing.T) {
	dir := t.TempDir()
	s := open(t, dir, 2)
	must(t, s.upsert("a", []float32{1, 0}))
	must(t, s.upsert("b", []float32{0, 1}))
	flip := func(name string, at int) {
		path := filepath.Join(dir, name)
		data, err := os.ReadFile(path)
		must(t, err)
		data[at] ^= 1
		must(t, os.WriteFile(path, data, 0o644))
	}
	must(t, s.close())
	flip(walName, 14)
	if _, err := openStore(dir, 2); err == nil {
		t.Fatal("damaged WAL was accepted")
	}
	flip(walName, 14)
	if _, err := openStore(dir, 3); err == nil {
		t.Fatal("wrong dimensions were accepted")
	}
	s = open(t, dir, 2)
	must(t, s.cleanup())
	size := int(s.snapshotSize)
	must(t, s.close())
	for at := range size {
		flip(snapshotName, at)
		if _, err := openStore(dir, 2); err == nil {
			t.Fatalf("snapshot damaged at byte %d was accepted", at)
		}
		flip(snapshotName, at)
	}
}

func TestSearchDuringWrites(t *testing.T) {
	s := open(t, t.TempDir(), 4)
	s.minWAL = 500
	var wg sync.WaitGroup
	for g := range 4 {
		wg.Go(func() {
			r := rand.New(rand.NewSource(int64(g)))
			for range 100 {
				if err := s.upsert(strconv.Itoa(r.Intn(50)), randomVector(r, 4)); err != nil {
					t.Error(err)
				}
				if _, err := s.delete(strconv.Itoa(r.Intn(50))); err != nil {
					t.Error(err)
				}
				if _, err := s.search(randomVector(r, 4)); err != nil {
					t.Error(err)
				}
			}
		})
	}
	wg.Wait()
	contents(t, s)
}

// Kill a real process while it writes. Every write it confirmed must survive.
func TestKillWhileWriting(t *testing.T) {
	if dir := os.Getenv("CRASH_DIR"); dir != "" {
		writeForever(dir, os.Getenv("CRASH_ROUND"))
		return
	}
	dir := t.TempDir()
	r := rand.New(rand.NewSource(3))
	confirmed := map[string]bool{}
	for round := range 20 {
		cmd := exec.Command(os.Args[0], "-test.run=^TestKillWhileWriting$")
		cmd.Env = append(os.Environ(), "CRASH_DIR="+dir, "CRASH_ROUND="+strconv.Itoa(round))
		out, err := cmd.StdoutPipe()
		must(t, err)
		must(t, cmd.Start())
		lines := bufio.NewScanner(out)
		stopAfter, seen := 20+r.Intn(200), 0
		for lines.Scan() { // also reads what was printed before the kill landed
			if text, ok := strings.CutPrefix(lines.Text(), "saved "); ok && strings.HasSuffix(text, ".") {
				confirmed[text] = true
				if seen++; seen == stopAfter {
					must(t, cmd.Process.Kill())
				}
			}
		}
		cmd.Wait()
		if seen < stopAfter {
			t.Fatalf("round %d: the writer stopped by itself after %d writes", round, seen)
		}
		s, err := openStore(dir, 8)
		must(t, err)
		have := contents(t, s)
		for text := range confirmed {
			if _, ok := have[text]; !ok {
				t.Fatalf("round %d: confirmed %q was lost", round, text)
			}
		}
		if len(have) > len(confirmed)+round+1 {
			t.Fatalf("round %d: %d items, but only %d confirmed", round, len(have), len(confirmed))
		}
		if round == 19 && s.snapshotSize == 0 {
			t.Fatal("cleanup never ran")
		}
		must(t, s.close())
	}
	t.Logf("%d confirmed writes survived 20 kills", len(confirmed))
}

func writeForever(dir, round string) {
	s, err := openStore(dir, 8)
	if err != nil {
		fmt.Println(err)
		os.Exit(1)
	}
	s.minWAL = 300 // clean up every few writes, so kills land there too
	r := rand.New(rand.NewSource(4))
	for i := 0; ; i++ {
		text := fmt.Sprintf("%s-%d.", round, i)
		if err := s.upsert(text, randomVector(r, 8)); err != nil {
			fmt.Println(err)
			os.Exit(1)
		}
		fmt.Println("saved " + text)
	}
}

func randomVector(r *rand.Rand, dim int) []float32 {
	v := make([]float32, dim)
	for i := range v {
		v[i] = float32(r.NormFloat64())
	}
	return v
}
