package main

import (
	"bytes"
	"cmp"
	"encoding/json"
	"fmt"
	"io"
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
		vect.vector = append(vect.vector, vec...)
	}

	return vect.vector, nil
}

func (vect *vector) search(query []float32) ([]*scores, error) {
	if len(query) != vect.dim {
		return nil, fmt.Errorf("query vector of different dimension")
	}
	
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