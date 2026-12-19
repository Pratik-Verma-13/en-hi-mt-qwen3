from pathlib import Path


MODEL = "Qwen/Qwen3-4B-Instruct-2507"
DATASET = "cfilt/iitb-english-hindi"

SEED = 42
ADAPTER = "pratik-kr-verma/fine-tuned-Qwen4B"


Root = Path(__file__).parent            # /home/pratik/Desktop/NLP/en-hi-mt-qwen3

DATA_DIR = Root / "data"
TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test.csv"
VAL_CSV = DATA_DIR / "val.csv"

OUTPUT_ROOT = ""

if Path("/content/drive/MyDrive").exists():
    OUTPUT_ROOT = "/content/drive/MyDrive"
else:
    OUTPUT_ROOT = DATA_DIR / "outputs"

PRED_DIR = OUTPUT_ROOT / "predictions"
SCORE_DIR = OUTPUT_ROOT / "scores"
FIG_DIR = OUTPUT_ROOT / "figures"
LORA_DIR = OUTPUT_ROOT / "logs"

SYSTEM_PROMPT="You are a professional English-to-Hindi translator."

USER_TEMPLATE="""Translate the following English sentence to Hindi.
Output only the hindi translation in Devanagari script, with no explanation, notes or transliteration.

English: {en}"""

DTYPE = "bfloat16"
BATCH_SIZE = 16
