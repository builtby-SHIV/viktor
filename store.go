package main

import (
	"errors"
	"fmt"
	"log"
	"math"
	"os"
	"path/filepath"
	"sync"
)

const (
	maxDim  = 65536
	maxText = 1 << 20 // 1 MiB

	defaultMinWAL = 64 << 20 // clean up once the WAL passes 64 MiB...
	snapshotShare = 4        // ...or 1/4 of the snapshot, whichever is larger
)

// errInvalid marks errors caused by the caller's input.
var errInvalid = errors.New("invalid input")

// store makes a vector survive restarts and crashes, and safe to use from many
// requests at once. snapshot.vec holds everything at one moment, and wal.log
// holds every change made since then.
type store struct {
	dir string

	// writeMu lets one change happen at a time. It is held during slow disk
	// work, so searches, which only need mu, are not blocked by it.
	writeMu      sync.Mutex
	wal          *os.File
	walSize      int64
	snapshotSize int64
	minWAL       int64
	retryAt      int64 // after a failed cleanup, wait until the WAL is this big
	broken       error // set when the WAL can no longer be trusted

	// mu protects what is inside vect. That changes only while both locks are
	// held, so holding either one is enough to read it.
	mu   sync.RWMutex
	vect *vector
}

// openStore loads the snapshot, then applies the changes in the WAL. Only one
// process may have a folder open at a time.
func openStore(dir string, dim int) (*store, error) {
	if dim < 1 || dim > maxDim {
		return nil, fmt.Errorf("%w: dimensions must be between 1 and %d", errInvalid, maxDim)
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	s := &store{dir: dir, minWAL: defaultMinWAL, vect: &vector{dim: dim, pos: map[string]int{}}}

	// A leftover temporary file means a cleanup was interrupted.
	if err := os.Remove(s.path(tempName)); err != nil && !errors.Is(err, os.ErrNotExist) {
		return nil, err
	}
	if err := s.loadSnapshot(); err != nil {
		return nil, fmt.Errorf("load snapshot: %w", err)
	}
	if err := s.openWAL(); err != nil {
		return nil, fmt.Errorf("load WAL: %w", err)
	}
	return s, nil
}

// close closes the WAL. Nothing needs saving: every change is already on disk.
func (s *store) close() error {
	s.writeMu.Lock()
	defer s.writeMu.Unlock()
	if s.wal == nil {
		return nil
	}
	err := s.wal.Close()
	s.wal = nil
	s.broken = errors.New("store is closed")
	return err
}

// upsert adds a text, or overwrites its vector if it already exists.
func (s *store) upsert(text string, vec []float32) error {
	if err := errors.Join(checkText(text), s.checkVector(vec)); err != nil {
		return err
	}
	s.writeMu.Lock()
	defer s.writeMu.Unlock()
	return s.commit(change{op: opUpsert, text: text, vector: vec})
}

// replace swaps oldText for newText in one all-or-nothing change.
func (s *store) replace(oldText, newText string, vec []float32) error {
	if err := errors.Join(checkText(oldText), checkText(newText), s.checkVector(vec)); err != nil {
		return err
	}
	s.writeMu.Lock()
	defer s.writeMu.Unlock()
	return s.commit(change{op: opReplace, oldText: oldText, text: newText, vector: vec})
}

// delete removes a text and reports whether it existed.
func (s *store) delete(text string) (bool, error) {
	if err := checkText(text); err != nil {
		return false, err
	}
	s.writeMu.Lock()
	defer s.writeMu.Unlock()
	if _, ok := s.vect.pos[text]; !ok {
		return false, s.broken
	}
	if err := s.commit(change{op: opDelete, text: text}); err != nil {
		return false, err
	}
	return true, nil
}

// search returns the closest texts, best first.
func (s *store) search(query []float32) ([]*scores, error) {
	if err := s.checkVector(query); err != nil {
		return nil, err
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.vect.search(query)
}

func (s *store) len() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return len(s.vect.ids)
}

// commit makes a change permanent, then visible. The caller holds writeMu.
func (s *store) commit(c change) error {
	if err := s.appendWAL(c); err != nil {
		return err
	}
	s.mu.Lock()
	err := s.apply(c)
	s.mu.Unlock()
	if err != nil {
		return err
	}

	// The change is already safe, so a failed cleanup must not fail the write.
	if s.walSize > max(s.minWAL, s.snapshotSize/snapshotShare, s.retryAt) {
		if err := s.cleanup(); err != nil {
			s.retryAt = s.walSize + s.minWAL
			log.Printf("cleanup failed, will retry later: %v", err)
		}
	}
	return nil
}

// apply changes memory only. Applying the same list of changes twice gives the
// same items, which is why the WAL needs no sequence numbers.
func (s *store) apply(c change) error {
	switch c.op {
	case opUpsert:
		_, err := s.vect.add(c.text, c.vector)
		return err
	case opReplace:
		return s.vect.replace(c.oldText, c.text, c.vector)
	case opDelete:
		s.vect.delete(c.text)
	}
	return nil
}

func (s *store) path(name string) string { return filepath.Join(s.dir, name) }

func checkText(text string) error {
	if text == "" || len(text) > maxText {
		return fmt.Errorf("%w: text must be between 1 and %d bytes", errInvalid, maxText)
	}
	return nil
}

// checkVector rejects vectors that normalize can't scale to length 1.
func (s *store) checkVector(vec []float32) error {
	if len(vec) != s.vect.dim {
		return fmt.Errorf("%w: vector has %d numbers, want %d", errInvalid, len(vec), s.vect.dim)
	}
	var sum float32
	for _, v := range vec {
		sum += v * v
	}
	if !(sum > 0) || math.IsInf(float64(sum), 0) {
		return fmt.Errorf("%w: vector must be finite and not all zeros", errInvalid)
	}
	return nil
}
