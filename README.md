# Text Summarizer using T5 Transformer

## Project Overview

A web-based abstractive text summarization application that leverages a fine-tuned T5 transformer model to automatically generate concise summaries from conversational text. Built with FastAPI backend and HTML/JavaScript frontend, the application provides real-time summarization for conversation-style inputs without requiring model retraining.

---

## Features

✅ **Abstractive Text Summarization** - Generates human-like summaries using deep learning  
✅ **Pre-trained T5 Model** - Fine-tuned on SAMSum dataset for conversation summarization  
✅ **FastAPI Backend** - High-performance REST API for predictions  
✅ **Interactive Web Interface** - Simple, responsive HTML/CSS frontend  
✅ **Real-time Processing** - Instant summary generation  
✅ **Locally Hosted** - Run on local machine without cloud dependency  
✅ **Scalable Architecture** - Ready for deployment and extension  

---

## Technologies Used

| Component | Technology |
|-----------|-----------|
| **Backend Framework** | FastAPI |
| **ML Framework** | Hugging Face Transformers, PyTorch |
| **Model** | T5 Transformer |
| **Dataset** | SAMSum (conversation dataset) |
| **Data Processing** | Pandas, NumPy |
| **Frontend** | HTML5, CSS3, Vanilla JavaScript |
| **Environment** | Python 3.8+ |

---

## Dataset Information

**Dataset**: SAMSum (Samsung Conversations with Abstracts Multimodal Dataset)

**Characteristics**:
- Contains conversation-style text pairs
- Human-written abstractive summaries
- Real dialogue data from messaging platforms
- Diverse conversation topics and lengths

**Purpose**: Fine-tuning the T5 model for conversation summarization tasks

---

## Model Information

**Model Architecture**: T5 (Text-to-Text Transfer Transformer)
- **Framework**: Hugging Face Transformers
- **Pre-training**: Trained on SAMSum dataset
- **Task**: Abstractive summarization
- **Model Location**: `saved_summary_model/`

**Training Configuration**:
- **Epochs**: 10
- **Training Framework**: Hugging Face Trainer
- **Batch Size**: 8
- **Learning Rate**: starting from 0 (default)

---

## Project Structure

```
Text_Summarizer/
├── app.py                              # FastAPI backend and routes
├── text_summary.py                     # Model loading and inference logic
├── index.html                          # Frontend HTML interface
│                      
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── .gitignore                          # Git ignore patterns
├── saved_summary_model/                # Pre-trained T5 model weights
│  
└── sansum_dataset/                     # SAMSum dataset files
```

---

## Model Setup & Training

### Training the Model

Before running the application, you need to train and save the T5 model. Follow these steps:

### Step 1: Prepare Dataset

Ensure the `sansum_dataset/` folder contains the SAMSum dataset files:
```
sansum_dataset/
├── train.csv
├── validation.csv
└── test.csv
```

### Step 2: Train the Model

Run the text summarizer training script to train and save the best model:

```bash
python text_summary.py
```

This will:
- Load the SAMSum dataset
- Fine-tune the T5 model for 10 epochs
- Evaluate on validation data
- Save the best model to `saved_summary_model/` folder

**Expected Output**:
```
saved_summary_model/
├── config.json
├── pytorch_model.bin
├── tokenizer.json
└── training_logs.txt
```

### Step 3: Verify Model Saved Successfully

Ensure the `saved_summary_model/` directory exists with all model files:
```bash
# Check if model folder exists
ls saved_summary_model/
```

You should see:
- `config.json` - Model configuration
- `pytorch_model.bin` - Model weights
- `tokenizer.json` - Tokenizer vocabulary

---

## Installation & Usage

### Prerequisites
- Python 3.8 or higher
- Git
- 4GB+ RAM (for model inference)
- Virtual environment manager (recommended)

### Step 1: Clone Repository

```bash
git clone https://github.com/your-username/Text_Summarizer.git
cd Text_Summarizer
```

### Step 2: Create Virtual Environment

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Mac/Linux
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

**Key Dependencies**:
- fastapi
- uvicorn
- transformers
- torch
- pandas
- numpy

### Step 4: Run the Application

First, train and save the model:
```bash
python text_summary.py
```

Then, start the FastAPI server using Uvicorn (recommended for production):
```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

### Step 5: Access Application

Open your web browser and navigate to:
```
http://127.0.0.1:8000
```
or
```
http://localhost:8000
```

---

## How It Works

### Backend Flow (text_summary.py)
1. Load pre-trained T5 tokenizer from `saved_summary_model/`
2. Load pre-trained T5 model from `saved_summary_model/`
3. Tokenize input text with max length constraints
4. Generate summary using beam search (or configured decoding strategy)
5. Return decoded summary text

### API Endpoint

**Endpoint**: `POST /summarize`

**Request Format**:
```json
{
  "text": "Your conversation text here"
}
```

**Response Format**:
```json
{
  "summary": "Generated summary of the input text",
  "status": "success",
  "processing_time_ms": 250
}
```

### Frontend Flow (index.html)
1. User enters conversational text in textarea
2. JavaScript captures form submission
3. Sends POST request to `/summarize` endpoint
4. Displays generated summary on results panel
5. Shows processing time and character count reduction

---

## Example Usage

### Input Text
```
Alice: Hey Bob, did you finish the project?
Bob: Almost done. Just need to review the final part.
Alice: Great! When can you share it?
Bob: By end of day tomorrow.
Alice: Perfect, thanks!
```

### Generated Summary
```
Bob will share the finished project by end of day tomorrow.
```

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError` | Ensure virtual environment is activated and all dependencies installed: `pip install -r requirements.txt` |
| `CUDA out of memory` | Set environment variable `CUDA_VISIBLE_DEVICES=""` to force CPU usage, or reduce max_input_length |
| Port 8000 already in use | Change port: `uvicorn app:app --port 8001` |
| Model not found | Ensure `saved_summary_model/` directory exists in project root with model files |
| Slow inference | First request loads model into memory (normal). Subsequent requests are faster. Consider GPU acceleration. |
| Empty summary generated | Input text too short or ambiguous. Provide clear, structured text input. |