<p align="center">
  <img src="static/img/logo.svg" alt="MediBrain logo" width="96">
</p>

<h1 align="center">MediBrain</h1>
<p align="center"><b>One question · two models · one verdict</b><br>An intelligent healthcare assistant that compares two LLMs on the same medical question.</p>

![MediBrain: Groq and Gemini answer the same medical question side by side, with a verdict and scorecard](static/img/og-image.png)

MediBrain is a Retrieval-Augmented Generation (RAG) medical assistant that lets users ask health-related questions and receive accurate, context-aware responses by combining Large Language Models (LLMs) with a vector database built from The Gale Encyclopedia of Medicine.

Ask one question and two LLMs (Groq and Gemini) answer it side by side from the same medical-book context, followed by a **comparative analysis**: response time, length, grounding in the source text, and a blind scorecard from a third, neutral model. Each model can also be used on its own. Deployed on AWS with automated CI/CD using Docker and GitHub Actions.

**Live demo:** http://13.237.68.61

| Page | What it does |
|---|---|
| `/` | **Compare** – one question, both answers, verdict and scorecard |
| `/groq` | Chat with Groq on its own |
| `/gemini` | Chat with Gemini on its own |

> MediBrain is for information and learning only and is not a substitute for advice from a qualified health professional.

## Screenshots

| Compare – home | Compare – verdict & analysis |
|---|---|
| ![MediBrain home page with question box and how-it-works steps](docs/screenshots/01-compare-home.png) | ![Comparison result with verdict, both answers and metrics](docs/screenshots/02-compare-result.png) |
| **Groq chat** (`/groq`) | **Gemini chat** (`/gemini`) |
| ![Groq chat page](docs/screenshots/03-groq-chat.png) | ![Gemini chat page](docs/screenshots/04-gemini-chat.png) |

## Key Features

* Retrieval-Augmented Generation (RAG) for factual accuracy.

* Dual LLM Support
  * Groq – GPT-OSS 20B (ultra-fast responses)
  * Gemini 2.5 Flash (deeper clinical reasoning)

* Side-by-side model comparison with a comparative analysis.

* Vector Database with Pinecone.

* HuggingFace Sentence Transformers for embeddings.

* Flask-based Web Interface.

* Dockerized Deployment.

* AWS EC2 + ECR Hosting with GitHub Actions CI/CD.

* Secure API key management via environment variables and GitHub secrets.


## System Architecture

**Data Ingestion Pipeline**

* Medical PDF extracted.
* Text chunked using RecursiveCharacterTextSplitter.
* Embeddings generated using Sentence Transformers.
* Vectors stored in Pinecone.

**Query Execution Flow (RAG)**

* User submits a query.
* Relevant chunks retrieved from Pinecone (once, shared by both models).
* Retrieved context passed to Groq and Gemini in parallel.
* Grounded responses generated and compared.

## Dual LLM Strategy

**Groq (GPT-OSS 20B)**

* Ultra-low latency (often under 1s).
* Real-time triage, fast Q&A.

**Gemini 2.5 Flash**

* Deep reasoning & structure.
* Clinical explanations.

**But both models:**

* **Retrieve the same verified context.**
* **Are instructed to answer only from that context.**

## Comparative Analysis

For every question on the compare page:

| Measure | How it's computed |
|---|---|
| **Response time** | Time each model takes to generate its answer |
| **Words** | Length of each answer |
| **Context overlap** | % of the answer's key terms that also appear in the retrieved medical-book passages (a rough grounding check) |
| **Agreement** | % of key terms the two answers share |
| **Judge scorecard** | A third model (`qwen/qwen3.8-27b` on Groq) scores both answers 1–10 on accuracy, grounding, completeness, clarity and safety, and picks a winner with a one-line verdict, key differences, strengths and weaknesses |

The judge is from a different model family than both contestants and sees the answers **anonymously, in random order**, to avoid self-preference and position bias. It can be changed with the `JUDGE_MODEL` environment variable. If the judge is rate-limited (Groq's free tier caps its output tokens per minute), MediBrain falls back to `openai/gpt-oss-120b` (`JUDGE_FALLBACK_MODEL`) and labels the result, since that model shares a family with the Groq contestant.

## Tech Stack

**Language :** Python.

**LLMs :** Groq (GPT-OSS 20B), Google Gemini 2.5 Flash; judge: Qwen 3.8 27B (via Groq).

**RAG Framework :** LangChain.

**Vector DB :** Pinecone.

**Embeddings :** HuggingFace (sentence-transformers/all-MiniLM-L6-v2).

**Frontend :** HTML, CSS, JavaScript.

**Backend :** Flask.

**DevOps & Cloud :** Docker, GitHub Actions, AWS ECR, AWS EC2 (self-hosted runner), AWS IAM.


## Setup Instructions
**STEPS:**

Clone the repository
```
git clone https://github.com/ritheshvreddy/Medical-Chatbot
```
### Local setup

**Step 1 :**
Create Virtual Environment

```
python -m venv venv
source venv/bin/activate   # Linux / macOS
venv\Scripts\activate      # Windows
```
**Step 2 :**
Install the requirements

```
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```
**Step 3 :**
Create a .env file in the root directory and add your Pinecone, Groq, Gemini credentials as follows:

```
PINECONE_API_KEY="***************"
PINECONE_ENVIRONMENT="***************"
GROQ_API_KEY="***************"
GEMINI_API_KEY="***************"
```
**Step 4 :**
Run the following command to store embeddings to Pinecone (only needed once)

```
python store_index.py
```
**Step 5 :**
Run Locally

```
python app.py
```
Open http://localhost:5000 for the comparison page, `/groq` or `/gemini` for the individual chats. Both models load in the same app, so one command runs everything.

### AWS Cloud Deployment (EC2 + ECR + IAM + GitHub Actions)

Every push to `main` triggers `.github/workflows/cicd.yaml`:

1. **Continuous Integration** (GitHub-hosted runner): builds the Docker image and pushes it to Amazon ECR.
2. **Continuous Deployment** (self-hosted runner on EC2): pulls the new image, replaces the running container, and removes old images. The app is served on port 80.

API keys are never baked into the image (`.dockerignore` excludes `.env`); they are passed to the container at runtime from GitHub secrets.

**One-time setup**

**Step 1 :** Create an Amazon ECR repository (e.g. `medical-chatbot`) in your account's region.

**Step 2 :** Create an IAM user for GitHub Actions with permission to push and pull that one repository only (`ecr:GetAuthorizationToken`, plus layer upload/download and `ecr:PutImage` on the repository), and generate an access key.

**Step 3 :** Launch an EC2 instance
* Ubuntu 24.04
* Instance type: t3.small (2 GB RAM; free-tier eligible on new accounts)
* 20 GB gp3 disk
* Security group: inbound HTTP (80) only
* Optional: an instance role with `AmazonSSMManagedInstanceCore` to manage the server through AWS Systems Manager instead of SSH
* Optional: an Elastic IP so the address doesn't change on restart

**Step 4 :** On the instance, install Docker and add 2 GB of swap
```
sudo apt update && sudo apt install -y docker.io
sudo usermod -aG docker ubuntu
sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
```

**Step 5 :** Register the instance as a self-hosted runner
```
GitHub repo > Settings > Actions > Runners > New self-hosted runner > Linux, then run the commands shown (install it as a service with ./svc.sh install)
```

**Step 6 :** Set up GitHub secrets (Settings > Secrets and variables > Actions)
* AWS_ACCESS_KEY_ID
* AWS_SECRET_ACCESS_KEY
* AWS_DEFAULT_REGION (e.g. `ap-southeast-2`)
* ECR_REPO (e.g. `medical-chatbot`)
* PINECONE_API_KEY
* GROQ_API_KEY
* GEMINI_API_KEY

Enter secret values **without quotes**.

**Step 7 :** Push to `main`. The workflow builds, pushes and deploys automatically; the site is then available at `http://<EC2_PUBLIC_IP>/`.

Notes :
* Both LLMs and the comparison run in a single Docker container.
* The container restarts automatically if the server reboots.
* Stopping or terminating the EC2 instance will stop the application.

## Future Enhancements
1.	Multi-Modal Support: Allow users to upload images of skin conditions or lab reports for analysis.
2.	Voice Interface: Integrate Speech-to-Text to allow elderly patients to interact via voice.
3.	Chat History: Implement session memory so the bot remembers previous context in the conversation.
4.  Replace Flask dev server with Gunicorn
5.  Authentication & user sessions
6.  HTTPS with a custom domain
