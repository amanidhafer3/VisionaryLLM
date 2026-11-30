# Visionary AI Studio

A Streamlit chatbot with three tools:

| Tool | Model |
|---|---|
| Describe image | `Qwen/Qwen3.8-27B:cerebras` |
| Generate image | `Tongyi-MAI/Z-Image-Turbo`, with prompts improved by Qwen |
| Scan documents (Arabic / English) | `Qwen/Qwen3.8-27B:cerebras` |

## Run

```powershell
pip install -r requirements.txt
streamlit run app.py
```

Copy the settings you need from `.env.example` into `.env`. Only `HF_TOKEN` is required.

## Scanning documents

Qwen reads the image and returns the document type, key details, any tables and the full text.
Receipts and invoices are also saved to `receipts.db` (tables `receipts` and `receipt_items`),
which you can download as CSV from the app.

Images are sent to the Hugging Face inference providers.

For architecture, module reference, database schema and how to extend the app, see
[docs/TECHNICAL.md](docs/TECHNICAL.md).
