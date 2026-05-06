

# LLM
GROQ_MODEL        = "llama-3.3-70b-versatile"
LLM_TEMPERATURE   = 0.3
LLM_MAX_TOKENS    = 1500

# Flask
MAX_UPLOAD_BYTES  = 16 * 1024 * 1024 
DEBUG_MODE        = True
PORT              = 5000

# Analysis
OUTLIER_IQR_MULTIPLIER = 1.5           # standard Tukey fence
MAX_CORRELATIONS       = 5             # top N pairs to surface
TOP_CATEGORICAL_VALUES = 5             # top-N value_counts to include