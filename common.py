from pathlib import Path


EXP = "bpcc-5k"
MODEL = "Qwen/Qwen3-4B-Instruct-2507"

ROOT = Path(__file__).parent            # /home/pratik/Desktop/NLP/en-hi-mt-qwen3

SEED = 42

DRIVE_DIR = Path("/content/drive/MyDrive/en-hi-mt-qwen3")

if EXP == "iitb-5k":
    
    DATASET = "cfilt/iitb-english-hindi"
    ADAPTER = "pratik-kr-verma/fine-tuned-Qwen4B-v2"
    DATA_DIR = ROOT / "data" / "iitb"

    if DRIVE_DIR.exists():
        OUTPUT_ROOT = DRIVE_DIR / "iitb-5k"
    else:
        OUTPUT_ROOT = ROOT / "outputs" / "iitb-5k"

elif EXP == "bpcc-5k":

    DATASET = "ai4bharat/BPCC"
    ADAPTER = ""
    DATA_DIR = ROOT / "data" / "bpcc"

    if DRIVE_DIR.exists():
        OUTPUT_ROOT = DRIVE_DIR / "bpcc"
    else:
        OUTPUT_ROOT = ROOT / "outputs" / "bpcc"


TRAIN_CSV = DATA_DIR / "train.csv"
TEST_IITB_CSV = ROOT / "data" / "test_iitb.csv"
VAL_IITB_CSV = ROOT / "data" / "validation_iitb.csv"

TEST_BPCC_CSV = ROOT / "data" / "test_bpcc.csv"
VAL_BPCC_CSV = ROOT / "data" / "validation_bpcc.csv"


PRED_DIR = OUTPUT_ROOT / "predictions"
SCORE_DIR = OUTPUT_ROOT / "scores"
FIG_DIR = OUTPUT_ROOT / "figures"
LOG_DIR = OUTPUT_ROOT / "logs"
LORA_DIR = OUTPUT_ROOT / "lora"

for folder in [PRED_DIR, SCORE_DIR, FIG_DIR, LOG_DIR, LORA_DIR, TRAIN_CSV, TEST_BPCC_CSV]:
    folder.mkdir(parents=True, exist_ok=True)

SYSTEM_PROMPT="You are a professional English-to-Hindi translator."

USER_TEMPLATE="""Translate the following English sentence to Hindi.
Output only the hindi translation in Devanagari script, with no explanation, notes or transliteration.

English: {en}"""

DTYPE = "bfloat16"
BATCH_SIZE = 16

def build_messages(en):
  user_text = USER_TEMPLATE.format(en=en)
  messages=[
      {"role": "system", "content":SYSTEM_PROMPT},
      {"role": "user", "content": user_text}
  ]
  return messages

MAX_NEW_TOKENS = 512
