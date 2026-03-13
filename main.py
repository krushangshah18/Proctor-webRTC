import uvicorn
from pathlib import Path

KEY_FILE  = Path.home() / "key.pem"
CERT_FILE = Path.home() / "cert.pem"

if __name__ == "__main__":
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=8000,
        ssl_keyfile=str(KEY_FILE),
        ssl_certfile=str(CERT_FILE),
    )
