package main

import "math"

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