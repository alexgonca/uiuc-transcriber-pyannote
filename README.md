This repository uses [Illinois Computes Research Notebooks](https://jupyter.ncsa.illinois.edu/) and OpenAI's [Whisper](https://openai.com/index/whisper/) to transcribe texts in different languages.

# Installation

1. Open a terminal on JupyterLab and clone the repository with these commands:

```bash
git clone https://github.com/alexgonca/uiuc-transcriber-pyannote.git
git config --global --add safe.directory ~/uiuc-transcriber-pyannote
```

2. Create Hugging Face access token:
   1. Visit [huggingface.co]. If you don't have a user on the platform, create one. It is free.
   2. Click on your profile (top right) -> Settings -> Access Tokens -> Create new token.
   3. Choose "Fine-grained" (default).
   4. Fill out Token name: 'Diarization'.
   5. Select "Read access to contents of all public gated repos you can access".
   6. Scroll down and click on "Create Token".
   7. Make sure you "copy" the access token. We will need it in the next step of this tutorial.

3. Go back to the JupyterLab terminal. Execute this command: ```./setup.sh```

4. Open file ``settings.yml`` on JupyterLab and replace `paste-your-hugging-face-token-here` with the Hugging Face access token that you copied in step 2.

# Avoiding prompt hallucination

Each recording's `session.yml` includes a `prompt` field that biases Whisper's vocabulary. Whisper is prone to **echoing the prompt verbatim** into the transcript on low-confidence audio (silence, hesitation, crosstalk). The transcriber automatically strips any run of consecutive words that matches the prompt, but you can prevent most leakage at the source:

- **Use keywords, not sentences.** Prefer `Falantes: Alice, Bob. Termos: hegemonia, manuscrito.` over a paragraph describing the recording. Narrative prompts with incidental facts are what get regurgitated.
- **Don't rely on the prompt for language.** The `language:` field already pins the language; the prompt only needs vocabulary and spellings.
- **The prompt is optional.** For clean audio you can leave it nearly empty — an empty prompt cannot leak.

The strip threshold is configurable per recording via `prompt-leak-min-run` in `session.yml` (default `5`). Lower it (e.g. `4`) if short leaks slip through.

# Advanced

If you want to add the transcription virtual environment (venv) to Jupyter Notebook, open a terminal on JupyterLab, navigate to the folder where the venv is installed (in this example below, `whisperx_env`), and execute the following command:

```python
./whisperx_env/bin/python -m ipykernel install --user --name whisperx_env --display-name "WhisperX (System PyTorch)"
```
