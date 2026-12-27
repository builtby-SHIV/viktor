package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"
)

const maxBody = 16 << 20 // 16 MiB

// errEmbed marks failures of the embedding model rather than of the store.
var errEmbed = errors.New("embedding failed")

func serve(addr, dir string, dim int) error {
	// Listen first: starting the server twice by accident then fails here,
	// before the second copy touches the data files.
	listener, err := net.Listen("tcp", addr)
	if err != nil {
		return err
	}
	defer listener.Close()

	s, err := openStore(dir, dim)
	if err != nil {
		return err
	}
	defer s.close()

	server := &http.Server{Handler: newHandler(s, embed), ReadHeaderTimeout: 5 * time.Second}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	failed := make(chan error, 1)
	go func() { failed <- server.Serve(listener) }()
	log.Printf("%d items loaded, listening on http://%s", s.len(), listener.Addr())

	select {
	case err := <-failed:
		return err
	case <-ctx.Done():
		timeout, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		return server.Shutdown(timeout)
	}
}

// newHandler takes the embed function as a parameter so tests can run without
// Ollama.
func newHandler(s *store, embed func(string) ([]float32, error)) http.Handler {
	toVector := func(text string) ([]float32, error) {
		if err := checkText(text); err != nil {
			return nil, err
		}
		vec, err := embed(text)
		if err != nil {
			return nil, fmt.Errorf("%w: %w", errEmbed, err)
		}
		return vec, nil
	}
	mux := http.NewServeMux()

	handle(mux, "POST /upsert", func(in struct {
		Text string `json:"text"`
	}) (any, error) {
		vec, err := toVector(in.Text)
		if err != nil {
			return nil, err
		}
		return map[string]bool{"ok": true}, s.upsert(in.Text, vec)
	})
	handle(mux, "POST /replace", func(in struct {
		OldText string `json:"old_text"`
		NewText string `json:"new_text"`
	}) (any, error) {
		vec, err := toVector(in.NewText)
		if err != nil {
			return nil, err
		}
		return map[string]bool{"ok": true}, s.replace(in.OldText, in.NewText, vec)
	})
	handle(mux, "POST /delete", func(in struct {
		Text string `json:"text"`
	}) (any, error) {
		deleted, err := s.delete(in.Text)
		return map[string]bool{"deleted": deleted}, err
	})
	handle(mux, "POST /search", func(in struct {
		Text string `json:"text"`
	}) (any, error) {
		vec, err := toVector(in.Text)
		if err != nil {
			return nil, err
		}
		found, err := s.search(vec)
		if err != nil {
			return nil, err
		}
		type result struct {
			Text  string  `json:"text"`
			Score float32 `json:"score"`
		}
		results := make([]result, len(found))
		for i, f := range found {
			results[i] = result{f.id, f.score}
		}
		return map[string]any{"results": results}, nil
	})
	mux.HandleFunc("GET /stats", func(w http.ResponseWriter, r *http.Request) {
		reply(w, http.StatusOK, map[string]int{"items": s.len(), "dimensions": s.vect.dim})
	})

	// Stops other websites open in a browser from changing a local store.
	return http.NewCrossOriginProtection().Handler(mux)
}

// handle reads a JSON request, runs do, and writes the result as JSON.
func handle[In any](mux *http.ServeMux, pattern string, do func(In) (any, error)) {
	mux.HandleFunc(pattern, func(w http.ResponseWriter, r *http.Request) {
		var in In
		decoder := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxBody))
		decoder.DisallowUnknownFields() // catches misspelled fields
		if err := decoder.Decode(&in); err != nil {
			reply(w, http.StatusBadRequest, map[string]string{"error": fmt.Sprintf("bad JSON: %v", err)})
			return
		}
		out, err := do(in)
		switch {
		case errors.Is(err, errInvalid):
			reply(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
		case errors.Is(err, errEmbed):
			reply(w, http.StatusBadGateway, map[string]string{"error": err.Error()})
		case err != nil:
			log.Printf("%s: %v", pattern, err)
			reply(w, http.StatusInternalServerError, map[string]string{"error": "the store could not complete the request"})
		default:
			reply(w, http.StatusOK, out)
		}
	})
}

func reply(w http.ResponseWriter, status int, body any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(body)
}
