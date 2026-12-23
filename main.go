package main

func similarity(a, b []float32) float32 {
	if len(a) != len(b) {
		panic("vectors of different dimensions")
	} else {
		var sim float32
		for i := range len(a) {
			sim += a[i] * b[i]
		}

		return sim
	}
}