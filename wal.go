package main

import (
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"math"
	"os"
)

// One WAL record (all numbers little-endian):
//
//	length uint32 | checksum uint32 | payload
//
// The payload depends on the operation:
//
//	upsert:  1 | text length uint32 | text | vector
//	delete:  2 | text length uint32 | text
//	replace: 3 | old length uint32 | old text | new length uint32 | new text | vector
const (
	walName       = "wal.log"
	walHeaderSize = 8

	opUpsert  = 1
	opDelete  = 2
	opReplace = 3
)

var crcTable = crc32.MakeTable(crc32.Castagnoli)

type change struct {
	op      byte
	oldText string // replace only
	text    string
	vector  []float32 // not for delete
}

// appendWAL writes a change and waits until it is really on the disk.
func (s *store) appendWAL(c change) error {
	if s.broken != nil {
		return s.broken
	}
	record := encodeRecord(c)
	_, err := s.wal.WriteAt(record, s.walSize)
	if err == nil {
		err = s.wal.Sync()
	}
	if err != nil {
		// We can't know what reached the disk, so accept no more changes.
		// Reopening the store checks the file and recovers.
		s.broken = fmt.Errorf("WAL write failed, reopen the store: %w", err)
		return s.broken
	}
	s.walSize += int64(len(record))
	return nil
}

// openWAL applies every complete record and cuts off a half-written last one.
func (s *store) openWAL() (err error) {
	f, err := os.OpenFile(s.path(walName), os.O_RDWR|os.O_CREATE, 0o644)
	if err != nil {
		return err
	}
	defer func() {
		if err != nil {
			f.Close()
		}
	}()
	data, err := io.ReadAll(f)
	if err != nil {
		return err
	}
	good := 0
	for good < len(data) {
		payload, err := nextRecord(data[good:], s.maxPayload())
		if errors.Is(err, errTorn) {
			break
		}
		if err != nil {
			return fmt.Errorf("at byte %d: %w", good, err)
		}
		c, err := s.decodeChange(payload)
		if err != nil {
			return fmt.Errorf("at byte %d: %w", good, err)
		}
		if err := s.apply(c); err != nil {
			return fmt.Errorf("at byte %d: %w", good, err)
		}
		good += walHeaderSize + len(payload)
	}
	if good < len(data) {
		if err := f.Truncate(int64(good)); err != nil {
			return err
		}
	}
	if err := f.Sync(); err != nil {
		return err
	}
	if err := syncDir(s.dir); err != nil {
		return err
	}
	s.wal, s.walSize = f, int64(good)
	return nil
}

// errTorn means the last record was only partly written, so it was never
// confirmed and can be dropped.
var errTorn = errors.New("half-written record")

// nextRecord returns the first payload in data. Damage in the last record is
// what a crash leaves behind. Damage with more data after it is something else,
// and dropping it would lose confirmed changes, so that is a real error.
func nextRecord(data []byte, maxPayload int64) ([]byte, error) {
	if len(data) < walHeaderSize {
		return nil, errTorn
	}
	length := int64(binary.LittleEndian.Uint32(data))
	want := binary.LittleEndian.Uint32(data[4:])
	rest := data[walHeaderSize:]
	if length == 0 || length > maxPayload {
		if allZero(data) { // space was reserved, but the data never arrived
			return nil, errTorn
		}
		return nil, errors.New("damaged record length")
	}
	if length > int64(len(rest)) {
		return nil, errTorn
	}
	payload := rest[:length]
	if crc32.Checksum(payload, crcTable) != want {
		if length == int64(len(rest)) {
			return nil, errTorn
		}
		return nil, errors.New("damaged record: checksum doesn't match")
	}
	return payload, nil
}

func (s *store) maxPayload() int64 { return 1 + 2*(4+maxText) + int64(s.vect.dim)*4 }

func encodeRecord(c change) []byte {
	size := walHeaderSize + 1 + 4 + len(c.oldText) + 4 + len(c.text) + 4*len(c.vector)
	b := make([]byte, walHeaderSize, size)
	b = append(b, c.op)
	if c.op == opReplace {
		b = appendText(b, c.oldText)
	}
	b = appendText(b, c.text)
	b = appendFloats(b, c.vector)
	payload := b[walHeaderSize:]
	binary.LittleEndian.PutUint32(b, uint32(len(payload)))
	binary.LittleEndian.PutUint32(b[4:], crc32.Checksum(payload, crcTable))
	return b
}

func (s *store) decodeChange(b []byte) (change, error) {
	c := change{op: b[0]}
	b = b[1:]
	if c.op < opUpsert || c.op > opReplace {
		return c, fmt.Errorf("unknown operation %d", c.op)
	}
	ok := true
	if c.op == opReplace {
		if c.oldText, b, ok = cutText(b); !ok {
			return c, errors.New("damaged text length")
		}
	}
	if c.text, b, ok = cutText(b); !ok {
		return c, errors.New("damaged text length")
	}
	want := s.vect.dim * 4
	if c.op == opDelete {
		want = 0
	}
	if len(b) != want {
		return c, fmt.Errorf("vector has %d numbers, but the store was opened with %d", len(b)/4, s.vect.dim)
	}
	c.vector = make([]float32, len(b)/4)
	readFloats(c.vector, b)
	return c, nil
}

func appendText(b []byte, text string) []byte {
	b = binary.LittleEndian.AppendUint32(b, uint32(len(text)))
	return append(b, text...)
}

func cutText(b []byte) (text string, rest []byte, ok bool) {
	if len(b) < 4 {
		return "", nil, false
	}
	n := int64(binary.LittleEndian.Uint32(b))
	b = b[4:]
	if n > int64(len(b)) {
		return "", nil, false
	}
	return string(b[:n]), b[n:], true
}

func appendFloats(b []byte, v []float32) []byte {
	for _, x := range v {
		b = binary.LittleEndian.AppendUint32(b, math.Float32bits(x))
	}
	return b
}

func readFloats(dst []float32, b []byte) {
	for i := range dst {
		dst[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
	}
}

func allZero(b []byte) bool {
	for _, x := range b {
		if x != 0 {
			return false
		}
	}
	return true
}
