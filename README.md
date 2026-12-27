# viktor

A small vector database written in Go, using only the standard library.

You give it text. It turns the text into a vector with a local
[Ollama](https://ollama.com) model, stores it, and finds the stored texts whose
meaning is closest to your query. Confirmed writes survive crashes.

## Getting started

You need Go 1.26 or newer, and Ollama running with the embedding model:

```sh
ollama pull nomic-embed-text
```

Start the server from this folder:

```sh
go run .
```

| Flag | Default | Meaning |
|---|---|---|
| `-addr` | `127.0.0.1:8080` | Address to listen on |
| `-data` | `data` | Folder for the data files |
| `-dim` | `768` | How many numbers each vector has; must match the model |

## API

Every `POST` takes a JSON body.

| Request | Body | Response |
|---|---|---|
| `POST /upsert` | `{"text": "dogs are loyal pets"}` | `{"ok": true}` |
| `POST /replace` | `{"old_text": "...", "new_text": "..."}` | `{"ok": true}` |
| `POST /delete` | `{"text": "..."}` | `{"deleted": true}`, or `false` if it wasn't there |
| `POST /search` | `{"text": "puppy"}` | Up to 5 results, best first |
| `GET /stats` | | `{"items": 3, "dimensions": 768}` |

The text is also the ID, so each text is stored once, and deleting or replacing
one needs its exact text. If `old_text` doesn't exist, `/replace` just adds
`new_text`.

Example search response, with scores from -1 to 1:

```json
{"results": [{"text": "dogs are loyal pets", "score": 0.596}]}
```

Errors look like `{"error": "..."}`, with status 400 for bad input, 502 if
Ollama fails, and 500 if the store fails.

Example from PowerShell:

```powershell
Invoke-RestMethod http://127.0.0.1:8080/search -Method Post -ContentType application/json -Body '{"text":"puppy"}' | ConvertTo-Json
```

## How it works

All vectors are held in memory in one long `[]float32`, scaled to length 1.
Search compares the query with every one of them.

There are two files on disk:

- `snapshot.vec` holds everything at one moment.
- `wal.log` (the write-ahead log) holds every change made since then.

**Writing:** a change is added to the WAL and synced to disk, then applied in
memory, then confirmed.

**Starting:** the snapshot is loaded and the WAL is replayed over it. A
half-written last record is dropped, because it was never confirmed. Any other
damage stops the store from opening rather than silently losing data.

**Cleaning up:** when the WAL passes 64 MiB or a quarter of the snapshot size,
whichever is larger, a new snapshot is written and the WAL is emptied. Searches
keep working meanwhile, but writes wait.

### File formats

All numbers are little-endian.

```
snapshot.vec
  header   "VEC1" | dimensions uint32 | count uint64
  body     all vectors (float32) | all texts (length uint32 | bytes)
  footer   checksum uint32

wal.log, one record after another
  length uint32 | checksum uint32 | payload

  payload
    upsert   1 | text | vector
    delete   2 | text
    replace  3 | old text | new text | vector
```

Each text in a payload is stored as its length (`uint32`), then its bytes.
Checksums are CRC-32C.

## Code

| File | Contents |
|---|---|
| `main.go` | The in-memory vectors, similarity, embedding, and flags |
| `store.go` | Locking, input checks, and the order of each write |
| `wal.go` | Writing and replaying the log |
| `snapshot.go` | Saving, loading and cleaning up |
| `api.go` | The HTTP server |

## Tests

```sh
go test .
```

Ollama isn't needed. One test repeatedly kills a real process while it writes,
then checks that no confirmed write was lost.

## Limitations

- Search checks every vector, so it slows down as you add more.
- Everything must fit in memory.
- There is no login, so keep it on `127.0.0.1`.
- Never run two servers on the same data folder.
- Use a new data folder if you change the embedding model. Vectors from
  different models can't be compared.
