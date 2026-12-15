import os


class Settings:
    pg_dsn = os.getenv("PG_DSN", "postgresql://city:city@localhost:5432/city")
    neo4j_uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    neo4j_user = os.getenv("NEO4J_USER", "neo4j")
    neo4j_password = os.getenv("NEO4J_PASSWORD", "cityintel123")
    kafka = os.getenv("KAFKA_BOOTSTRAP", "localhost:9092")
    model_dir = os.getenv("MODEL_DIR", "./models")
    scan_interval_s = int(os.getenv("SCAN_INTERVAL_S", "60"))
    # Optional: if set, the investigator writes its narrative with an LLM, constrained to the evidence
    anthropic_key = os.getenv("ANTHROPIC_API_KEY", "")
    llm_model = os.getenv("LLM_MODEL", "claude-sonnet-5-5")


settings = Settings()

TOPIC_INCIDENTS = "city.incidents"
TOPIC_EVENTS = "city.events"
TOPIC_CROWD = "city.crowd"
TOPIC_NEWS = "city.news"
