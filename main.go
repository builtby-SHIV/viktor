package main

import (
	"cmp"
	"fmt"
	"math"
	"slices"
)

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

func (vect *vector) search(query []float32) []*scores {
	var similar []*scores
	
	for id, off := range vect.pos {
		score := similarity(query, vect.vector[off: off + vect.dim])
		similar = append(similar, &scores{ id, score })
	}

	slices.SortFunc(similar, func(a, b *scores) int {
			return cmp.Or(
				cmp.Compare(a.score, b.score),
				cmp.Compare(a.id, b.id),
			)
		})

	return similar[:5]
}