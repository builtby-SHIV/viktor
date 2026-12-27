package main

import (
	"bytes"
	"cmp"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"math"
	"net/http"
	"slices"
	"time"
)

const (
	ollamaEmbedURL = "http://localhost:11434/api/embed"
	embedModel     = "nomic-embed-text"
)

var embedClient = &http.Client{Timeout: 60 * time.Second}

type vector struct {
	vector	[]float32
	pos		map[string]int
	ids		[]string // ids[i] belongs to vector[i*dim : (i+1)*dim]
	dim		int
}

type scores struct {
	id		string
	score	float32
}

func similarity(vec1, vec2 []float32) float32 {
	if len(vec1) != len(vec2) {
		panic("vectors of different dimensions")
	} else {
		var sim float32
		for i := range len(vec1) {
			sim += vec1[i] * vec2[i]
		}

		return sim
	}
}

func normalize(vec []float32) []float32 {
	var sum float32
	
	for _, v := range vec {
		sum += (v * v)
	}
	
	res := math.Sqrt(float64(sum))

	for i := range len(vec) {
		vec[i] = (vec[i] / float32(res))
	}

	return vec
}

func (vect *vector) add(id string, vec []float32) ([]float32, error) {
	if len(vec) != vect.dim {
		return nil, fmt.Errorf("vector of a different dimension")
	}
	
	off, ok := vect.pos[id]
	vec = normalize(vec)
	if ok {
		vect.vector = slices.Replace(vect.vector, off, off + vect.dim, vec...)
	} else {
		vect.pos[id] = len(vect.vector)
		vect.ids = append(vect.ids, id)
		vect.vector = append(vect.vector, vec...)
	}

	return vect.vector, nil
}

// delete fills the gap with the last vector, so nothing else has to move.
func (vect *vector) delete(id string) bool {
	off, ok := vect.pos[id]
	if !ok {
		return false
	}

	last := len(vect.vector) - vect.dim
	lastID := vect.ids[len(vect.ids)-1]

	copy(vect.vector[off:off+vect.dim], vect.vector[last:])
	vect.ids[off/vect.dim] = lastID
	vect.pos[lastID] = off
	delete(vect.pos, id)

	vect.ids[len(vect.ids)-1] = "" // let the garbage collector free the string
	vect.ids = vect.ids[:len(vect.ids)-1]
	vect.vector = vect.vector[:last]

	return true
}

// replace swaps oldID for newID. If oldID doesn't exist, newID is simply added.
func (vect *vector) replace(oldID, newID string, vec []float32) error {
	if len(vec) != vect.dim {
		return fmt.Errorf("vector of a different dimension")
	}

	off, oldExists := vect.pos[oldID]
	_, newExists := vect.pos[newID]

	if oldExists && !newExists {
		vect.ids[off/vect.dim] = newID
		vect.pos[newID] = off
		delete(vect.pos, oldID)
	} else if oldID != newID {
		vect.delete(oldID)
	}

	_, err := vect.add(newID, vec)
	return err
}

func (vect *vector) search(query []float32) ([]*scores, error) {
	if len(query) != vect.dim {
		return nil, fmt.Errorf("query vector of different dimension")
	}
	
	query = normalize(slices.Clone(query))
	var similar []*scores
	
	for id, off := range vect.pos {
		score := similarity(query, vect.vector[off: off + vect.dim])
		similar = append(similar, &scores{ id, score })
	}

	slices.SortFunc(similar, func(a, b *scores) int {
			return cmp.Or(
				cmp.Compare(b.score, a.score),
				cmp.Compare(a.id, b.id),
			)
		})

	return similar[:min(5, len(similar))], nil
}

func embed(text string) ([]float32, error) {
	if text == "" {
		return nil, fmt.Errorf("cannot embed empty text")
	}

	body, err := json.Marshal(map[string]any{
		"model":    embedModel,
		"input":    text,
		"truncate": false,
	})
	if err != nil {
		return nil, fmt.Errorf("encoding embed request: %w", err)
	}

	resp, err := embedClient.Post(ollamaEmbedURL, "application/json", bytes.NewReader(body))
	if err != nil {
		return nil, fmt.Errorf("calling ollama: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		msg, _ := io.ReadAll(io.LimitReader(resp.Body, 1024))
		return nil, fmt.Errorf("ollama returned %s: %s", resp.Status, bytes.TrimSpace(msg))
	}

	var result struct {
		Embeddings [][]float32
	}
	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		return nil, fmt.Errorf("decoding embed response: %w", err)
	}
	if len(result.Embeddings) != 1 {
		return nil, fmt.Errorf("expected 1 embedding, got %d", len(result.Embeddings))
	}

	return result.Embeddings[0], nil
}

func main() {
	addr := flag.String("addr", "127.0.0.1:8080", "address to listen on")
	dir := flag.String("data", "data", "folder for the snapshot and WAL")
	dim := flag.Int("dim", 768, "how many numbers each vector has")
	flag.Parse()

	if err := serve(*addr, *dir, *dim); err != nil {
		log.Fatal(err)
	}
}
