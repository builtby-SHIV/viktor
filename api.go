package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"
)

const maxBody = 16 << 20 // 16 MiB

var errEmbed = errors.New("embedding failed")

func serve(addr, dir string, dim int) error {
	s, err := openStore(dir, dim)
	if err != nil {
		return err
	}
	defer s.close()

	server := &http.Server{Addr: addr, Handler: routes(&api{s, embed}), ReadHeaderTimeout: 5 * time.Second}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	failed := make(chan error, 1)
	log.Printf("%d items loaded, starting on http://%s", s.len(), addr)
	go func() { failed <- server.ListenAndServe() }()

	select {
	case err := <-failed:
		return err
	case <-ctx.Done():
		timeout, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		return server.Shutdown(timeout)
	}
}

// embed is a field so tests can run without Ollama.
type api struct {
	store *store
	embed func(string) ([]float32, error)
}

func routes(a *api) http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /upsert", a.upsert)
	mux.HandleFunc("POST /replace", a.replace)
	mux.HandleFunc("POST /delete", a.delete)
	mux.HandleFunc("POST /search", a.search)
	mux.HandleFunc("GET /stats", a.stats)

	return http.NewCrossOriginProtection().Handler(mux)
}

func (a *api) upsert(w http.ResponseWriter, r *http.Request) {
	var in struct {
		Text string `json:"text"`
	}
	if !readJSON(w, r, &in) {
		return
	}
	vec, err := a.toVector(in.Text)
	if err == nil {
		err = a.store.upsert(in.Text, vec)
	}
	reply(w, map[string]bool{"ok": true}, err)
}

func (a *api) replace(w http.ResponseWriter, r *http.Request) {
	var in struct {
		OldText string `json:"old_text"`
		NewText string `json:"new_text"`
	}
	if !readJSON(w, r, &in) {
		return
	}
	vec, err := a.toVector(in.NewText)
	if err == nil {
		err = a.store.replace(in.OldText, in.NewText, vec)
	}
	reply(w, map[string]bool{"ok": true}, err)
}

func (a *api) delete(w http.ResponseWriter, r *http.Request) {
	var in struct {
		Text string `json:"text"`
	}
	if !readJSON(w, r, &in) {
		return
	}
	deleted, err := a.store.delete(in.Text)
	reply(w, map[string]bool{"deleted": deleted}, err)
}

func (a *api) search(w http.ResponseWriter, r *http.Request) {
	var in struct {
		Text string `json:"text"`
	}
	if !readJSON(w, r, &in) {
		return
	}
	var found []*scores
	vec, err := a.toVector(in.Text)
	if err == nil {
		found, err = a.store.search(vec)
	}

	type result struct {
		Text  string  `json:"text"`
		Score float32 `json:"score"`
	}
	results := make([]result, len(found))
	for i, f := range found {
		results[i] = result{f.id, f.score}
	}
	reply(w, map[string]any{"results": results}, err)
}

func (a *api) stats(w http.ResponseWriter, r *http.Request) {
	reply(w, map[string]int{"items": a.store.len(), "dimensions": a.store.vect.dim}, nil)
}

func (a *api) toVector(text string) ([]float32, error) {
	if err := checkText(text); err != nil {
		return nil, err
	}
	vec, err := a.embed(text)
	if err != nil {
		return nil, fmt.Errorf("%w: %w", errEmbed, err)
	}
	return vec, nil
}

func readJSON(w http.ResponseWriter, r *http.Request, in any) bool {
	decoder := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxBody))
	decoder.DisallowUnknownFields() // catches misspelled fields
	if err := decoder.Decode(in); err != nil {
		reply(w, nil, fmt.Errorf("%w: bad JSON: %w", errInvalid, err))
		return false
	}
	return true
}

func reply(w http.ResponseWriter, body any, err error) {
	status := http.StatusOK
	if err != nil {
		message := err.Error()
		switch {
		case errors.Is(err, errInvalid):
			status = http.StatusBadRequest
		case errors.Is(err, errEmbed):
			status = http.StatusBadGateway
		default:
			log.Print(err)
			status, message = http.StatusInternalServerError, "the store could not complete the request"
		}
		body = map[string]string{"error": message}
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(body)
}
