package main

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"os"
	"runtime"
)

// snapshot.vec (all numbers little-endian):
//
//	header:  "VEC1" | dimensions uint32 | count uint64
//	body:    all vectors | all texts (each: length uint32 | bytes)
//	footer:  checksum uint32 of everything before it
const (
	snapshotName       = "snapshot.vec"
	tempName           = "snapshot.tmp"
	magic              = "VEC1"
	snapshotHeaderSize = 16
	footerSize         = 4
	floatsPerChunk     = 16384
)

// cleanup saves everything in memory as the new snapshot, then empties the WAL.
// A crash at any point leaves either the old snapshot with the full WAL, or the
// new snapshot, so nothing is lost. The caller holds writeMu; searches continue.
func (s *store) cleanup() error {
	size, err := s.writeSnapshot(s.path(tempName))
	if err != nil {
		return err
	}
	if err := os.Rename(s.path(tempName), s.path(snapshotName)); err != nil {
		return err
	}
	if err := syncDir(s.dir); err != nil {
		return err
	}
	s.snapshotSize = size

	err = s.wal.Truncate(0)
	if err == nil {
		err = s.wal.Sync()
	}
	if err != nil {
		s.broken = fmt.Errorf("emptying the WAL failed, reopen the store: %w", err)
		return s.broken
	}
	s.walSize, s.retryAt = 0, 0
	return nil
}

func (s *store) writeSnapshot(path string) (size int64, err error) {
	f, err := os.Create(path)
	if err != nil {
		return 0, err
	}
	defer func() { err = errors.Join(err, f.Close()) }()

	// bufio remembers the first error and returns it from Flush.
	checksum := crc32.New(crcTable)
	w := bufio.NewWriterSize(io.MultiWriter(f, checksum), 1<<20)

	header := append(make([]byte, 0, snapshotHeaderSize), magic...)
	header = binary.LittleEndian.AppendUint32(header, uint32(s.vect.dim))
	header = binary.LittleEndian.AppendUint64(header, uint64(len(s.vect.ids)))
	w.Write(header)

	buf := make([]byte, 0, floatsPerChunk*4)
	for v := s.vect.vector; len(v) > 0; {
		n := min(len(v), floatsPerChunk)
		w.Write(appendFloats(buf[:0], v[:n]))
		v = v[n:]
	}
	for _, text := range s.vect.ids {
		w.Write(binary.LittleEndian.AppendUint32(buf[:0], uint32(len(text))))
		w.WriteString(text)
	}
	if err := w.Flush(); err != nil {
		return 0, err
	}
	if _, err := f.Write(binary.LittleEndian.AppendUint32(nil, checksum.Sum32())); err != nil {
		return 0, err
	}
	if err := f.Sync(); err != nil {
		return 0, err
	}
	info, err := f.Stat()
	if err != nil {
		return 0, err
	}
	return info.Size(), nil
}

func (s *store) loadSnapshot() error {
	f, err := os.Open(s.path(snapshotName))
	if errors.Is(err, os.ErrNotExist) {
		return nil // a new store
	}
	if err != nil {
		return err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return err
	}
	bodySize := info.Size() - snapshotHeaderSize - footerSize
	if bodySize < 0 {
		return errors.New("file is too short")
	}

	checksum := crc32.New(crcTable)
	file := bufio.NewReaderSize(f, 1<<20)
	r := io.TeeReader(io.LimitReader(file, snapshotHeaderSize+bodySize), checksum)

	header := make([]byte, snapshotHeaderSize)
	if _, err := io.ReadFull(r, header); err != nil {
		return err
	}
	if string(header[:4]) != magic {
		return errors.New("not a VEC1 snapshot")
	}
	if dim := binary.LittleEndian.Uint32(header[4:]); dim != uint32(s.vect.dim) {
		return fmt.Errorf("vectors have %d numbers, but the store was opened with %d", dim, s.vect.dim)
	}
	// Check the count against the file size before reserving memory for it.
	count := binary.LittleEndian.Uint64(header[8:])
	if count > uint64(bodySize)/uint64(s.vect.dim*4+4) {
		return errors.New("damaged: count doesn't fit the file size")
	}

	s.vect.vector = make([]float32, int(count)*s.vect.dim)
	buf := make([]byte, floatsPerChunk*4)
	for v := s.vect.vector; len(v) > 0; {
		n := min(len(v), floatsPerChunk)
		if _, err := io.ReadFull(r, buf[:n*4]); err != nil {
			return err
		}
		readFloats(v[:n], buf)
		v = v[n:]
	}
	s.vect.ids = make([]string, count)
	s.vect.pos = make(map[string]int, count)
	for i := range s.vect.ids {
		if _, err := io.ReadFull(r, buf[:4]); err != nil {
			return err
		}
		n := binary.LittleEndian.Uint32(buf)
		if n > maxText {
			return errors.New("damaged text length")
		}
		text := make([]byte, n)
		if _, err := io.ReadFull(r, text); err != nil {
			return err
		}
		s.vect.ids[i] = string(text)
		s.vect.pos[s.vect.ids[i]] = i * s.vect.dim
	}
	if extra, err := io.Copy(io.Discard, r); err != nil || extra > 0 {
		return errors.Join(errors.New("damaged: unexpected extra data"), err)
	}
	if _, err := io.ReadFull(file, buf[:footerSize]); err != nil {
		return err
	}
	if binary.LittleEndian.Uint32(buf) != checksum.Sum32() {
		return errors.New("damaged: checksum doesn't match")
	}
	if len(s.vect.pos) != len(s.vect.ids) {
		return errors.New("damaged: the same text appears twice")
	}
	s.snapshotSize = info.Size()
	return nil
}

// syncDir makes file creation and renames permanent. Windows doesn't support
// syncing a folder, so there we rely on NTFS's own journal.
func syncDir(dir string) error {
	if runtime.GOOS == "windows" {
		return nil
	}
	d, err := os.Open(dir)
	if err != nil {
		return err
	}
	defer d.Close()
	return d.Sync()
}
