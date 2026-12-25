# RohitAI VectorEngine — corrected edition

An educational **C++ vector database and local retrieval-augmented generation (RAG) application**. It includes a browser UI, three search algorithms and distance metrics, a 2D PCA visualization, a REST API, and Ollama-backed document embeddings and answers.

**Maintainer:** Rohit.

RohitAI VectorEngine is a renamed and corrected edition of an existing project shared by a friend, with permission to adapt it, bug fixes, validation, and regression tests. See the attribution section below.

## Features

- 20 built-in, 16-dimensional demo vectors across computer science, math, food, and sports.
- Brute-force exact search, KD-tree exact search (cosine uses full traversal), and a simplified approximate HNSW graph.
- Cosine distance, Euclidean distance, and Manhattan distance; each demo HNSW metric has its own index.
- Real PCA projection of demo vectors and the query; the 16D browser embeddings are deterministic keyword-based educational features, not learned semantic embeddings.
- Document chunking (250 words, 30-word overlap) with real embeddings through a local Ollama model.
- RAG with retrieved source chunks, dimension checks, and explicit handling of absent relevant material.
- Localhost HTTP API with input validation and bounded payloads.
- In-memory storage; all inserted data is cleared when the application restarts.

## Quick start on Windows (no AI installation required for demo)

### Option A: Run the prebuilt Windows ZIP from GitHub Actions

If you prefer not to install a compiler, publish the source files (including the hidden `.github` folder) to a GitHub repository with Actions enabled. The included **Build Windows executable** workflow builds a native Windows x64 executable, runs the regression tests on Windows, and uploads an artifact named `RohitAI-Windows-x64` only if the steps succeed. Go to your repository's Actions tab, select the workflow, and run it on the main branch if it did not start automatically. After a successful run, open its Summary and download the artifact ZIP. Extract all its files together, then double-click `START_ROHITAI.bat`. Open the localhost URL printed in the terminal (normally http://127.0.0.1:8080/).

The workflow has been included for you but has not been executed on GitHub from this environment. The supplied source ZIP intentionally has no prebuilt Windows executable. Do not run the old executable from the original archive.

### Option B: Build and run on your laptop

Install Git if you plan to publish the code, but Git and Python are not required to run the core application. The C++ compiler is required the first time you build.

### 1. Install the C++ compiler


1. Install **MSYS2** using the Windows installer at https://www.msys2.org/.
2. Open **MSYS2 UCRT64** from the Start menu.
3. Run the following commands in that MSYS2 terminal:

```bash
pacman -Syu
```

If MSYS2 asks you to close the terminal, reopen **UCRT64** and run `pacman -Syu` again. Then install the compiler:

```bash
pacman -S --needed mingw-w64-ucrt-x86_64-gcc
```

The standard installation location is `C:\msys64\ucrt64\bin`. The included batch files automatically add this location to the PATH for their own processes. For another installation location, add the corresponding UCRT64 bin folder to your PATH.

### 2. Extract and open the project

Extract the ZIP into a folder such as `C:\VectorEngine`. Open the extracted folder containing `main.cpp` in VS Code.

Open an integrated **Command Prompt** terminal (Terminal → New Terminal → Command Prompt).

### 3. Build and start

Double-click **START_ROHITAI.bat** in File Explorer. On the first launch it builds the engine automatically if `db.exe` is absent. Keep the terminal window open. You can also use the following commands in your integrated terminal:

```cmd
build.bat
run.bat
```

If the VS Code terminal is PowerShell instead:

```powershell
.\build.bat
.\run.bat
```

The build script produces a fresh `db.exe` from the included source. The old executable in the original ZIP was deliberately not reused. If changing C++ source, run the build script again.

### 4. Open the application

Open **http://127.0.0.1:8080/** in any browser. The server binds only to your computer, not the public internet.

Use the Search tab to try **binary tree**, **sushi**, or **basketball**. Change the search algorithm and distance metric, use the top-k slider, run the comparison, and insert/delete vectors.

Ollama may appear offline. This is normal: the entire demo search and visualization works without Ollama and without API keys. Document ingestion and Ask AI require local models.

Press Ctrl+C in the server terminal to stop it.

### Manual Windows compilation

With the MSYS2 UCRT64 compiler on PATH:

```cmd
g++ -std=c++17 -O2 -Wall -Wextra -D_WIN32_WINNT=0x0A00 -DWINVER=0x0A00 -static -pthread main.cpp -o db.exe -lws2_32 -lcrypt32
```

Run `db.exe` from Command Prompt or `.\db.exe` from PowerShell.

The build requests static linking of compiler libraries to reduce runtime DLL requirements. Windows 10/11 x64 is the target. If you build with a nonstandard compiler or dynamic linking and get a missing DLL message, use `run.bat` or ensure that compiler's bin folder is on PATH. Native Windows verification is performed by the included workflow when you run it successfully.

## Enable local RAG with Ollama (optional)

1. Install Ollama from https://ollama.com/.
2. Open another terminal and pull the embedding and generation models:

```cmd
ollama pull nomic-embed-text
ollama pull llama3.2:1b
```

The **1B model is recommended for a laptop with 8 GB RAM**. Actual speed and availability depend on your hardware; close other heavy apps if necessary. The original default is `llama3.2` (3B), which you can pull instead if your machine can handle it.

3. Start Ollama if it is not already running:

```cmd
ollama serve
```

If it reports that port 11434 is already in use, the Ollama application may already be running. Check with `ollama list`.

4. Stop the vector engine and set the model to match the model you pulled before restarting.

Command Prompt:

```cmd
set OLLAMA_GEN_MODEL=llama3.2:1b
run.bat
```

PowerShell:

```powershell
$env:OLLAMA_GEN_MODEL="llama3.2:1b"
.\run.bat
```

5. Refresh the browser. Open **Documents**, enter a title and text (for example notes on dynamic programming), and choose **Embed & Insert**. Then open **Ask AI**, ask a relevant question, and expand the retrieved context chips.

No external API key, PostgreSQL installation, Docker, paid LLM service, or Node.js is necessary for either the demo or locally hosted AI. Downloading Ollama models initially requires internet access.

### Configuration (environment variables, optional)

| Variable | Default | Purpose |
|---|---|---|
| VECTOR_PORT | 8080 | HTTP server port |
| OLLAMA_PORT | 11434 | Local Ollama HTTP port |
| OLLAMA_EMBED_MODEL | nomic-embed-text | Document embedding model |
| OLLAMA_GEN_MODEL | llama3.2 | Generation model |

For example, use `set VECTOR_PORT=8081` in Command Prompt before `run.bat` if port 8080 is busy. The browser frontend uses the same origin so it automatically works on the changed port. Open the printed address.

Keep the same embedding model while documents are stored. A dimension mismatch is rejected. Different models with the same dimensions still have incompatible vector spaces; restart and reinsert your documents when changing models.

## Linux / macOS (C++17 compiler)

```bash
bash build.sh
./db
```

The Linux build was verified using GCC 14.2. Windows and macOS builds require local verification. The build script uses g++ by default; set CXX=clang++ if needed.

## Architecture

```text
Browser UI
  ├─ Demo tab → deterministic 16D features → VectorDB
  │                ├─ Brute force (exact)
  │                ├─ KD-tree (exact)
  │                └─ HNSW (approximate, index per metric)
  │              → ranked results + PCA visualization
  └─ Documents / Ask AI → local Ollama embeddings
                    → separate DocumentDB → chunk retrieval
                    → local Ollama generation → answer + sources
```

The HNSW implementation is intentionally simplified, not a production implementation. Search performance depends on the data and metric; an approximate index can miss neighbors. KD-tree cannot use Euclidean-style axis pruning for cosine distance and therefore checks the full tree in that mode. The benchmark displays a 20-run average of local search execution time, not HTTP or model latency.

## REST API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | / | Browser application |
| GET | /health | Server health |
| GET | /status | Ollama availability and database state |
| GET | /stats | Vector count and supported algorithms |
| GET | /items | Demo vectors |
| GET | /search?v=...&k=5&metric=cosine&algo=hnsw | Search 16D vectors |
| GET | /benchmark?v=...&k=5&metric=cosine | Compare algorithms |
| GET | /hnsw-info | Cosine graph statistics |
| POST | /insert | Insert demo vector (metadata, category, embedding) |
| DELETE | /delete/:id | Delete demo vector |
| POST | /doc/insert | Add document (title, text) |
| GET | /doc/list | Document chunk previews |
| DELETE | /doc/delete/:id | Delete a chunk |
| POST | /doc/search | Retrieve chunks (question, optional k) |
| POST | /doc/ask | RAG answer (question, optional k) |

Example in a Windows Command Prompt:

```cmd
curl "http://127.0.0.1:8080/search?v=0.9,0.8,0.7,0.6,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1&k=3&metric=cosine&algo=hnsw"
```

POST requests require Content-Type: application/json. Invalid inputs return HTTP 400; missing records return 404; missing documents return 409; unavailable Ollama embedding/generation returns 503. Requests are bounded to 512 KB. The demo store and document store each permit up to 5,000 entries; document text input is capped at 50,000 bytes. All information is in memory, so do not depend on this as durable storage.

## Tests

With a compiled executable named db.exe (Windows) or db (Linux/macOS), optionally install Python and run:

```cmd
python tests/test_api.py
```

These tests launch a fresh server on random local ports and simulate the Ollama API without model downloads. They cover the three algorithms and metrics, exact KD-tree agreement with brute force, insert/delete, malformed JSON, Unicode, HNSW recovery after deletion, unavailable Ollama and simulated document/RAG requests.

Optional frontend logic checks (requires Node.js, only for tests):

```cmd
node tests/test_frontend.js
```

See TEST_REPORT.md for verification details and limitations.
## Project Screenshots

![Screenshot 1](images/ph1.png)

![Screenshot 2](images/ph2.png)

![Screenshot 3](images/ph3.png)

![Screenshot 4](images/ph4.png)

![Screenshot 5](images/ph5.png)

![Screenshot 6](images/ph6.png)
## GitHub and deployment

Suggested repository for this edition (create it on GitHub before using the URL): `https://github.com/rohitsingh7rk/RohitAI-VectorEngine`.

Commit the source, headers, build scripts, README, tests and the `.github/workflows/windows-build.yml` workflow. The executable, environment files and local artifacts are excluded by .gitignore. A GitHub repository stores source code; you still need to run the native application and Ollama on a computer.

This is a localhost educational demo, not a public production database. It lacks authentication, per-user isolation, persistent storage, quotas, robust model lifecycle management and production monitoring. Do not expose it publicly without addressing those limitations.

## Attribution and license

**Maintainer of this edition:** Rohit.

Adapted from a friend's existing vector engine project, with permission reported by the maintainer. Original implementation and interface credit belongs to the original creator; this edition does not claim sole authorship. The original README identified the project license as MIT. Bug fixes and testing are documented in TEST_REPORT.md.

The supplied cpp-httplib header retains its copyright and MIT notice for Yuji Hirose. See THIRD_PARTY_NOTICES.md.
