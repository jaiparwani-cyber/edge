# JanConnect: Edge AI Real-Time Speech Translation System

**Authors:** Jai Parwani (27249), Venkatesh Moningi (25980), Naveen A B (26187)

**Course Website:** https://www.samy101.com/edge-ai-26/

JanConnect is an edge AI-powered real-time speech translation system that translates Hindi speech to Malayalam speech on a Raspberry Pi 4, achieving under 3-second latency without cloud dependency.

## Features
- Real-time Hindi → Malayalam speech translation
- Edge deployment on Raspberry Pi 4 (8GB RAM)
- PyTorch-quantized models for efficiency
- WebSocket-based client-server architecture
- Hardware button for TTS engine toggle (gTTS/eSpeak)
- Model comparison and evaluation tools

## Hardware Requirements
- Raspberry Pi 4 Model B (8GB RAM recommended)
- USB microphone
- Powered speakers (3.5mm or USB)
- GPIO button (optional, for TTS toggle)
- MicroSD card (32GB+)

## Software Setup on Raspberry Pi

### 1. Install Raspberry Pi OS
- Download Raspberry Pi OS (64-bit) from [raspberrypi.com](https://www.raspberrypi.com/software/)
- Flash to SD card using Raspberry Pi Imager
- Boot and configure (enable SSH, set hostname to "janconnect")

### 2. Update System
```bash
sudo apt update && sudo apt upgrade -y
```

### 3. Create Models Directory and Download Base Models
```bash
mkdir models
cd models

# Download Vosk Hindi STT model
wget https://alphacephei.com/vosk/models/vosk-model-small-hi-0.22.zip
unzip vosk-model-small-hi-0.22.zip

# Download NLLB model files into models/nllb or allow transformers to fetch them automatically
# For manual download: git lfs install && git clone https://huggingface.co/facebook/nllb-200-distilled-600M models/nllb
# Place quantized checkpoint at models/nllb_quant/nllb_quant.pt if available or use FP32 by editing clienta.py
```

### 4. Install Dependencies
```bash
sudo apt install python3-pip pyaudio portaudio19-dev espeak-ng git
pip3 install -r requirements.txt
```

### 5. Download Dataset for Training
- **Hindi-Malayalam Translation Dataset**: Download from [IndiaAI](https://aikosh.indiaai.gov.in/home/datasets/details/hindi_to_malayalam_translation_benchmark_dataset.html)
- Store downloaded dataset locally and point `train_nllb.py` to the dataset path.

### 6. Configure Audio
```bash
# Install PipeWire (optional, for advanced audio routing)
sudo apt install pipewire pipewire-pulse
```

## Running the System

### Option 1: Manual Run
1. **Start Server (STT)**:
   ```bash
   python3 servera.py
   ```
   Server runs on ws://0.0.0.0:8765

2. **Start Client (Translation + TTS)** (in another terminal):
   ```bash
   python3 clienta.py
   ```

3. **Speak Hindi into microphone** - system will translate to Malayalam speech.

### Option 2: Systemd Service (Auto-start)
```bash
sudo cp servera.py /opt/janconnect/server.py
sudo cp clienta.py /opt/janconnect/client.py

# Create systemd service file
sudo nano /etc/systemd/system/janconnect.service
```

Add to service file:
```
[Unit]
Description=JanConnect Speech Translation Service
After=network.target

[Service]
Type=simple
User=pi
WorkingDirectory=/home/pi/janconnect
ExecStart=/usr/bin/python3 /opt/janconnect/server.py & /usr/bin/python3 /opt/janconnect/client.py
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable janconnect
sudo systemctl start janconnect
```

## Model Comparison, Training, and Quantization

### Run Initial Model Comparison
```bash
# Use the notebook to compare STT and NMT model candidates
jupyter notebook modelcmp.ipynb
```

### Fine-tune Models
```bash
# Fine-tune NLLB on Hindi-Malayalam dataset (download from IndiaAI first)
python3 train_nllb.py

# Fine-tune and prune the Vosk Hindi speech model
python3 train_prune_vosk.py
```

> Note: Vosk STT is used as a pre-trained model in this repo; there is no Vosk fine-tuning script included.

### Quantize the NLLB Model
```bash
python3 quantize_nllb.py
```

### Evaluate Performance
```bash
python3 evaluate_models.py
```

## Configuration
- Edit `config.json` for model paths and hyperparameters
- GPIO pin 16 is used for TTS toggle button (connect button between pin 16 and GND)

## Troubleshooting
- **Audio Issues**: Check microphone with `arecord -l` and speakers with `aplay -l`
- **Model Loading**: Ensure sufficient RAM (8GB recommended)
- **WebSocket Errors**: Check firewall and port 8765 availability
- **Quantization**: If INT8 fails, use FP32 by modifying clienta.py

## Project Structure
```
janconnect/
├── clienta.py          # Client (translation + TTS)
├── servera.py          # Server (STT)
├── modelcmp.ipynb      # Model comparison notebook
├── train_nllb.py       # NLLB translation fine-tuning script
├── train_prune_vosk.py # Vosk Hindi STT fine-tuning and pruning script
├── quantize_nllb.py    # Quantization script
├── evaluate_models.py  # Evaluation script
├── config.json         # Configuration
├── requirements.txt    # Dependencies
├── report.md           # Full project report
├── models/             # Vosk and NLLB model folders
├── tests/              # Unit tests
```

## Performance Metrics
- **End-to-End Latency**: ~3 seconds
- **BLEU Score**: 28.4 (after INT8 compression)
- **WER**: 22.3% (Hindi STT)
- **RAM Usage**: 1.6GB peak
- **Power**: 6.5W active

## License
This project is for educational purposes. Models and datasets have their respective licenses.

## Contact
For issues or contributions, refer to the report.md for team details.

## Vedio presentation
https://drive.google.com/file/d/1VJCXUCR4AthT1Fj7uRUSzNRkORj-nlbj/view?usp=sharing
