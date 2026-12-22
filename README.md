# ResearchAI

**A Python-based AI research assistant for scientific research, academic paper discovery, web search, PDF analysis, and mathematical problem-solving.**

ResearchAI brings several research tools together in one terminal-based application. It uses cloud LLMs through OpenRouter and integrates web search, academic databases, PDF extraction, and symbolic mathematics to help users investigate technical and scientific topics.

## Features

- **AI Chat:** Ask technical, scientific, and general research questions using OpenRouter models.
- **Web Search:** Search the web for relevant information and research sources.
- **Webpage Extraction:** Retrieve and extract readable content from webpages.
- **Academic Paper Discovery:** Search academic metadata through OpenAlex and Crossref.
- **Research Mode:** Combine web and academic search results to support research-oriented answers.
- **PDF Analysis:** Extract text from local research papers and ask questions about them.
- **Open-Access Downloads:** Find and download available open-access academic papers.
- **Symbolic Mathematics:** Perform calculations, differentiation, integration, factorisation, equation solving, and simplification using SymPy.
- **Conversation History:** Maintain a local chat history between sessions.

## Tech Stack

- Python
- OpenRouter API
- OpenAI Python SDK
- DuckDuckGo Search (`ddgs`)
- OpenAlex API
- Crossref API
- PyMuPDF
- SymPy
- BeautifulSoup
- Requests

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/ResearchAI.git
cd ResearchAI
```

### 2. Create a virtual environment

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project directory.

```env
OPENROUTER_API_KEY=your_api_key_here
RESEARCHAI_MODEL=openrouter/free
OPENALEX_API_KEY=
```

Get an API key from [OpenRouter](https://openrouter.ai/).

Never upload your `.env` file or expose your API key publicly.

### 5. Run ResearchAI

```bash
python main.py
```

## Available Commands

| Command | Description |
|---|---|
| `/help` | Display available commands |
| `/web query` | Search the web |
| `/open URL` | Extract webpage content |
| `/papers query` | Search academic papers |
| `/research query` | Perform combined research |
| `/download query` | Find and download an open-access paper |
| `/pdf "path"` | Load a local PDF |
| `/askpdf question` | Ask questions about the loaded PDF |
| `/calc simplify expression` | Simplify a mathematical expression |
| `/calc factor expression` | Factorise an expression |
| `/calc expand expression` | Expand an expression |
| `/calc diff expression, x` | Differentiate with respect to x |
| `/calc integrate expression, x` | Integrate with respect to x |
| `/calc solve expression, x` | Solve an equation for x |
| `/calc eval expression` | Evaluate an expression |
| `/save` | Save conversation history |
| `/clear` | Clear the current conversation |
| `EXIT` | Exit the application |

## Example Usage

**Ask a scientific question**

```text
Explain Fick's second law for diffusion in a polymer coating.
```

**Search academic literature**

```text
/papers polymer coating drying diffusion coefficient
```

**Perform research**

```text
/research solvent diffusion in polymer films
```

**Analyse a PDF**

```text
/pdf "C:\Users\User\Documents\research_paper.pdf"
```

Then:

```text
/askpdf Explain the methodology used in this paper.
```

**Solve a mathematical problem**

```text
/calc diff x**2 * exp(-x), x
```

## Project Structure

```text
ResearchAI/
│
├── main.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
├── LICENSE
├── CONTRIBUTING.md
└── SECURITY.md
```

Runtime data, including downloaded papers and conversation history, is stored locally in `researchai_data/`.

## Limitations

- AI response quality depends on the selected OpenRouter model and its availability.
- Free models may have rate limits, changing availability, and variable reasoning quality.
- Academic search results may contain metadata or abstracts rather than complete papers.
- PDF extraction may not correctly capture complex equations, tables, figures, or scanned documents.
- OCR may require a separate Tesseract installation.
- Symbolic mathematical calculations do not independently validate the physical assumptions of a scientific model.
- ResearchAI is an experimental research assistant, not a replacement for peer-reviewed sources or independent verification.

## Future Improvements

- Better scientific equation and LaTeX handling.
- Improved PDF understanding, including tables and figures.
- Citation-aware research synthesis.
- Numerical computation and plotting.
- Research project workspaces.
- More robust source verification.
- Support for additional academic databases and research APIs.

## Contributing

Contributions, bug reports, and feature suggestions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).

---

**ResearchAI — Bringing AI, academic research, and scientific computing into one terminal.**
