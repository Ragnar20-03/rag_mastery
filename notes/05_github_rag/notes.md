# Project 5: GitHub Codebase RAG — Notes

---

## Best Use Cases

| Use Case | Example Query |
|----------|--------------|
| Code understanding | "Explain the authentication flow" |
| Bug finding | "Find all places where user input is not validated" |
| Navigation | "Where is JWT verified?" |
| Architecture | "How does the payment service talk to the order service?" |
| Onboarding | "What does the UserService class do?" |
| Code review | "Which functions have no error handling?" |

Real-world: companies like Cursor, GitHub Copilot, Sourcegraph all use this pattern to make codebases searchable and explainable.

---

## Why Code Chunking Is Different From Text Chunking

With prose text (Projects 1–4):
```
"Employees are entitled to 20 days of paid vacation per year.
Vacation days accrue at 1.67 days per month..."
```
→ We split by character count (600 chars). Splitting mid-sentence is bad but rare.

With code:
```python
def authenticate(self, token: str) -> User:
    payload = jwt.decode(token, SECRET_KEY)   # ← if we split here...
    user = User.find(payload["user_id"])       # ← this line is useless alone
    return user
```
→ Splitting mid-function destroys meaning completely. A half-function is worthless.

**Rule:** Code must be chunked by logical structure, not character count.
- One function = one chunk
- One class = one chunk
- One method within a class = one chunk

---

## What is an AST?

AST = Abstract Syntax Tree.

When Python (or any language) reads your code, it first parses it into a tree structure. Every piece of code is a node in that tree.

Example:
```python
def greet(name):
    return "Hello " + name
```

AST representation:
```
Module
└── FunctionDef (name="greet")
    ├── arguments: [name]
    └── Return
        └── BinOp (+)
            ├── "Hello "
            └── Name (name)
```

We use the AST to find where each function/class starts and ends — so we can extract exactly that code as one chunk.

---

## What is Tree-sitter?

Tree-sitter is a library that builds ASTs for 40+ programming languages (Python, JS, TypeScript, Java, Go, Rust, C, etc.).

Python's built-in `ast` module only works for Python. Tree-sitter works for everything.

```
tree-sitter reads your file
    ↓
builds a tree of nodes (FunctionDef, ClassDef, MethodDef, etc.)
    ↓
we walk the tree and extract each function/class as one chunk
```

---

## What Gets Stored Per Chunk

Unlike previous projects where metadata was just filename + chunk_index, here we store rich code metadata:

```python
{
  "text":       "def authenticate(self, token):\n    ...",
  "name":       "authenticate",
  "type":       "function",          # function / class / method
  "language":   "python",
  "file_path":  "services/auth.py",
  "start_line": 42,
  "end_line":   67,
}
```

This means answers can cite: *"The `authenticate` function is in `services/auth.py` at lines 42–67"*

---

## Two Parsing Strategies

| Strategy | Used for | How |
|----------|----------|-----|
| `ast` module (built-in Python) | `.py` files | Python's own parser — 100% reliable |
| Tree-sitter | `.js`, `.ts`, `.java`, `.go`, etc. | External library, 40+ languages |
| Line-based fallback | `.json`, `.yaml`, `.md`, `.txt` | RecursiveCharacterTextSplitter |

---

## Libraries

| Library | Role | Alternative |
|---------|------|-------------|
| `ast` (built-in) | Parse Python files into AST | — |
| `tree-sitter` + `tree-sitter-languages` | Parse 40+ languages | `pygments` (lexer only, no AST) |
| `gitpython` | Clone GitHub repos programmatically | `subprocess git clone` |
| `chromadb` | Vector storage (same as before) | — |
| `ollama` | Embeddings + generation | — |

---

## Interview Q&A

**Q: Why can't you use the same chunking as for documents?**
> Code has logical structure — functions, classes, methods. Splitting a function in the middle destroys its meaning completely. We use AST parsing to find logical boundaries and keep each function/class as one complete, self-contained chunk.

**Q: What is Tree-sitter?**
> Tree-sitter is a parser library that builds ASTs for 40+ programming languages. It lets you treat code as structured data rather than raw text — you can ask "give me all functions in this file" rather than "split this into 600-char pieces."

**Q: What metadata do you store per code chunk?**
> File path, function/class name, type (function/class/method), language, start line, end line. This allows precise citations in answers — "The JWT verification is in `auth.py` at line 42."

**Q: How does vector search work on code?**
> The same way as text. The embedding model (nomic-embed-text) converts the function's code text into a 768-dim vector. Functions that do similar things end up with similar vectors. "Where is JWT verified?" embeds to a vector close to the `verify_token` function's vector.
