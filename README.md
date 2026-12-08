# AI Academic Assistant

A Streamlit application focused on processing uploaded course documents, retrieving relevant passages, and generating mark-calibrated answers with source document and page references.

## Requirements

- Python 3.11 or newer
- pip
- Semantic retrieval runs locally with Sentence Transformers and does not need an API key
- Answer generation and student evaluation run locally without an API key

## Local setup

Run these commands from the project directory.

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m streamlit run app.py
```

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501). To stop the server, press `Ctrl+C` in the terminal.

## Local retrieval

The first semantic indexing run downloads `sentence-transformers/all-MiniLM-L6-v2` into the local model cache. Later runs reuse the cached model. Choose **Semantic Search (local Sentence Transformer)** or **TF-IDF Keyword Search (local)** in Settings & Controls. These are independent retrieval methods; semantic mode does not fall back to TF-IDF when the local model fails.

## Run the application

```bash
python -m streamlit run app.py
```

Upload PDF or TXT course material, choose the retrieval method, wait for indexing to complete, enter a question, select a mark value, and choose **Get Answer**. Retrieved source passages, source filenames, page numbers, and the method-specific similarity score are available under **Verified Citations from PDF**.

StudyGenie first follows relevant figure numbers in the retrieved passages to the same PDF. A figure number named in the question takes priority. When a diagram is requested and no relevant numbered reference is found, StudyGenie can look for an original by topic. Results show the source filename, page, and figure number when available. If there is no suitable match, select **Block diagram** or **Flowchart** and click **Generate a diagram from PDF text**. The app uses relationships or workflow steps stated in a retrieved passage, cites its page, and offers the generated image as an SVG download.

Uploads and the SQLite history are stored locally under `data/`. These files are excluded from Git. Back them up before removing local data. The app currently has no user authentication or per-user storage isolation; keep it on a trusted network or use a private deployment for non-public course material.

### Answer length and coverage

StudyGenie ranks relevant points from the retrieved PDF and skips statements that repeat substantially the same content. For 2, 5, 10, and 15 marks, the writing guides are 60, 140, 260, and 380 words respectively. The answer shows the actual point count. A complete point may exceed the guide when no shorter point is available. Grading uses the marking rubric and its assigned marks.

## Grading with uploaded schemes and answer scripts

**Evaluate Answer** requires a confirmed answer and marking scheme and a confirmed student script. Teaching material uploaded in **Ask Questions** is used for retrieval only.

In **Evaluate Answer → Upload evaluation and solution schemes**, upload a combined scheme or separate marking and solution files, then choose **Read scheme files**. The app accepts PDFs and JPG/PNG pages in order. Image files and scanned PDFs use local Tesseract English language data. On macOS, install it with `brew install tesseract`.

Use **Question paper (optional)** when the scheme only lists a question number and solution. The app matches readable prompts by question number. Verify any OCR text, diagram-based solutions, and marks allocations against the original pages in the review.

Review each question number, question text, complete model answer, and mark total. Enter each criterion on a separate line in the format `Criterion | 2.5`. Select **Confirm marking scheme** when the breakdown adds up to the total for every question. The confirmed scheme is available for single question and full paper grading during the current session. Grades are estimates from the local rubric evaluator.

Under **Upload a student answer script**, upload one student's PDF or photos and select **Read student script**. Review the text and question numbers before selecting **Confirm student answers**. After both uploads are confirmed, select the questions to grade and use **Evaluate Answer Script** below the upload controls. StudyGenie matches answers to scheme entries by question number. Use **Single Question Grading** to grade one matched answer separately. Review handwritten scans carefully because OCR can misread words or question numbers.

## Optional demo material

The sample PDFs are generated locally and are not committed to the repository. To create them:

```bash
python generate_sample_pdf.py
python generate_cn_sample_pdf.py
```

The generated sample PDFs are available for local testing; they are not loaded into the app automatically.

## Tests

Several integration tests expect generated sample PDFs. Create them first using the commands above, then run the tests from the project directory:

```bash
python test_evaluator_scheme.py
python test_marks_based_generation.py
python test_pdf_isolation.py
python test_system.py
python verify_features.py
python -m unittest test_semantic_retrieval.py
```

These tests may write to the local upload directory and SQLite database. Use a disposable checkout when preserving existing local records matters.

## Deployment notes

The repository includes Streamlit theme/server defaults in `.streamlit/config.toml`. Configure the host to run `app.py` and install dependencies from `requirements.txt`.

This project has not been deployed or verified on a hosting provider. The current upload and history storage is local filesystem/SQLite storage, so a host with ephemeral storage will not preserve user documents or history across restarts. Add durable storage, access control, and per-user isolation before exposing it to multiple users or the public internet.

## Project modules

- `app.py` — Streamlit UI, session state, and workflow orchestration
- `pdf_processor.py` — PDF/TXT extraction and page-aware chunking
- `rag_engine.py` — document retrieval and source metadata
- `generator.py` — grounded answers, formatting, diagrams, and rubrics
- `evaluator.py` — student answer evaluation
- `database.py` — SQLite persistence
- `config.py` — paths, model names, and academic rubrics
