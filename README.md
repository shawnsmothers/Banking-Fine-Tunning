# Banking Compliance Policy Interpreter

An AI-powered banking compliance application that uses **Qwen2.5-0.5B-Instruct + LoRA fine-tuning** to convert unstructured banking policies into standardized, structured JSON.

The project demonstrates a practical business use case for fine-tuning: **specializing an LLM to consistently interpret, classify, and structure banking compliance information.**

## Use Case

Banks and financial institutions work with large amounts of unstructured regulatory and policy text.

Important information may need to be manually identified, including:

* Compliance area
* Obligated entity
* Customer type
* Trigger condition
* Required action
* Deadline
* Monetary threshold
* Exceptions
* Evidence required
* Control type
* Risk level

This application uses a fine-tuned language model to transform that unstructured information into a standardized JSON structure that could be consumed by other applications, databases, dashboards, or compliance workflows.

## Architecture

```text
Banking Compliance Policy
          |
          v
       Tokenizer
          |
          v
Qwen2.5-0.5B-Instruct
          +
Fine-Tuned LoRA Adapter
          |
          v
Structured Compliance JSON
          |
          v
       FastAPI
          |
          v
     Streamlit UI
```

## Why Fine-Tuning?

The purpose of fine-tuning is **not to store current banking regulations inside the model**.

Instead, LoRA fine-tuning specializes the base model for a repeatable task:

> Convert unstructured banking compliance language into a standardized compliance schema.

The responsibilities can be separated into:

| Component        | Purpose                                                      |
| ---------------- | ------------------------------------------------------------ |
| Qwen Base Model  | General language understanding                               |
| LoRA Fine-Tuning | Specialized banking compliance extraction and classification |
| Prompt           | Provides task instructions                                   |
| JSON Schema      | Defines the required output structure                        |
| FastAPI          | Provides model inference through an API                      |
| Streamlit        | Provides the user interface                                  |

A future implementation could add **RAG** to provide current regulations and organization-specific policies while fine-tuning continues to control specialized extraction behavior.

## Prerequisites

### 1. Train the LoRA Adapter First

> **Important:** You must have a trained banking compliance LoRA adapter before running the complete application.

The LoRA adapter should first be trained using **Google Colab** or another suitable GPU environment.

The training process should:

1. Load `Qwen/Qwen2.5-0.5B-Instruct`.
2. Prepare banking compliance training examples.
3. Tokenize the training dataset.
4. Fine-tune the model using LoRA/PEFT.
5. Save the trained adapter.
6. Download the adapter files to your local computer.

The local application performs **inference**, not training.

The downloaded adapter should contain files such as:

```text
adapter_config.json
adapter_model.safetensors
```

Place the adapter in:

```text
trained_models/
└── banking-compliance-lora/
    ├── adapter_config.json
    └── adapter_model.safetensors
```

Do not place the files inside an additional nested `banking-compliance-lora` directory.

## 2. Create a Virtual Environment

A Python virtual environment should be created before installing the project dependencies.

**Python 3.11 is recommended.**

### Windows PowerShell

```powershell
py -3.11 -m venv bankingFinetuning
```

Activate the environment:

```powershell
.\bankingFinetuning\Scripts\Activate.ps1
```

Verify Python:

```powershell
python --version
Get-Command python
```

The Python executable should point to the project's virtual environment:

```text
...\Banking Fine Tunning\bankingFinetuning\Scripts\python.exe
```

## 3. Install Requirements

With the virtual environment activated:

```powershell
python -m pip install --upgrade pip
python -m pip install -r req.txt
```

Major dependencies include:

```text
fastapi
uvicorn
streamlit
torch
transformers
peft
accelerate
python-dotenv
pydantic
```

If the machine-learning dependencies are not included in `req.txt`, install them with:

```powershell
python -m pip install torch transformers peft accelerate
```

Verify the installation:

```powershell
python -c "import torch, peft, transformers, accelerate; print('ML dependencies loaded successfully')"
```

## Project Structure

```text
Banking Fine Tunning/
│
├── app/
│   ├── __init__.py
│   ├── main.py
│   └── streamlit_ui.py
│
├── trained_models/
│   └── banking-compliance-lora/
│       ├── adapter_config.json
│       └── adapter_model.safetensors
│
├── bankingFinetuning/
│   └── Python virtual environment
│
├── req.txt
└── .env
```

## Running the Application

The application requires **two terminals**:

* Terminal 1: FastAPI backend
* Terminal 2: Streamlit frontend

### Start FastAPI

Make sure the virtual environment is activated.

```powershell
python -m uvicorn app.main:app --reload --port 8000
```

A successful startup should display:

```text
Uvicorn running on http://127.0.0.1:8000
Application startup complete.
```

FastAPI documentation:

```text
http://127.0.0.1:8000/docs
```

### Check Model Health

Before testing the application, check:

```text
http://127.0.0.1:8000/health
```

A successfully loaded model should return something similar to:

```json
{
  "status": "ok",
  "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
  "adapter_loaded": true,
  "adapter_error": null,
  "device": "cpu"
}
```

The first startup may take longer because the Qwen base model may need to be downloaded and cached locally.

### Start Streamlit

Keep the FastAPI terminal running.

Open a second terminal and activate the virtual environment:

```powershell
.\bankingFinetuning\Scripts\Activate.ps1
```

Start Streamlit:

```powershell
python -m streamlit run app\streamlit_ui.py
```

The interface should normally be available at:

```text
http://localhost:8501
```

## Example

### Input

```text
A bank must screen all customers against applicable sanctions
lists before processing a transaction. Transactions involving
a sanctioned customer must be blocked.
```

### Example Output

```json
{
  "rules": [
    {
      "compliance_area": "Sanctions",
      "obligated_entity": "bank",
      "customer_type": "any",
      "trigger_condition": "a sanctioned customer",
      "required_action": "screen or block activity according to sanctions requirements",
      "deadline": "before completion of the triggering activity",
      "threshold": null,
      "exception": null,
      "evidence_required": "sanctions screening result",
      "control_type": "preventive",
      "risk_level": "high"
    }
  ]
}
```

## Business Application

The project addresses a common enterprise problem:

```text
Unstructured Policy
        |
        v
AI Interpretation
        |
        v
Classification + Extraction
        |
        v
Structured Compliance Data
        |
        v
Human Review / Downstream Systems
```

A financial institution could potentially apply this approach to:

* Compliance control inventories
* Policy management
* Regulatory change management
* Risk dashboards
* Audit preparation
* Control mapping
* Workflow routing
* Compliance reporting
* Human-in-the-loop compliance review

Instead of employees manually converting large amounts of policy language into spreadsheets or structured systems, the model could provide an initial structured interpretation for professional review.

## Potential RAG Extension

Fine-tuning and RAG can serve different purposes within the same system:

```text
RAG
 |
 |-- Current regulations
 |-- Internal policies
 |-- Procedures
 |
 v
Current Knowledge
       +
Fine-Tuned Model
 |
 |-- Specialized extraction
 |-- Classification behavior
 |
 v
JSON Schema
 |
 v
Structured Compliance Data
 |
 v
Human Review
```

**RAG** can provide changing knowledge.

**Fine-tuning** can specialize how the model performs the task.

**The schema** defines how the output should be structured.

This separation allows regulations and policies to change without requiring the model to be retrained every time the underlying knowledge changes.



## Technology Stack

* Python 3.11
* Qwen2.5-0.5B-Instruct
* Hugging Face Transformers
* PEFT / LoRA
* PyTorch
* FastAPI
* Uvicorn
* Streamlit
* Google Colab

## Disclaimer

This project is intended as a demonstration of AI-assisted banking compliance information extraction.

Generated classifications and compliance interpretations should be validated by qualified professionals before being used for consequential regulatory, compliance, financial, or business decisions.
