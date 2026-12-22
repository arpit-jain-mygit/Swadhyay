"""AWS Lambda entry point. Mangum adapts the FastAPI app to Lambda's event format.

The Lambda is reached through its Function URL, the same way Vaiyavratti's API is.
"""

from mangum import Mangum

from app.main import app

handler = Mangum(app)
