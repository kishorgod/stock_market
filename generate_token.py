
from fyers_apiv3 import fyersModel
from getpass import getpass
import webbrowser

APP_ID = input("FYERS App ID: ").strip()
SECRET_ID = getpass("FYERS App Secret: ").strip()
REDIRECT_URI = input("Registered redirect URL: ").strip()

if not APP_ID or not SECRET_ID or not REDIRECT_URI:
    print("ERROR: App ID, Secret, and Redirect URL are required.")
    raise SystemExit(1)

session = fyersModel.SessionModel(
    client_id=APP_ID,
    secret_key=SECRET_ID,
    redirect_uri=REDIRECT_URI,
    response_type="code",
    grant_type="authorization_code",
)

login_url = session.generate_authcode()
print("\nOpening FYERS authorization page...")
print("If it does not open, copy the login URL printed below into your browser.")
print(login_url)
webbrowser.open(login_url)

input("\nAfter login, return here and press Enter to continue...")

auth_code = getpass(
    "Paste the NEW auth_code from your browser redirect URL: "
).strip()

if not auth_code:
    print("ERROR: Authorization code is empty.")
    raise SystemExit(1)

session.set_token(auth_code)
response = session.generate_token()

if isinstance(response, dict) and response.get("access_token"):
    with open("fyers_access_token.txt", "w", encoding="utf-8") as f:
        f.write(response["access_token"])
    print("SUCCESS: Access token saved to fyers_access_token.txt")
else:
    print("Token generation failed.")
    if isinstance(response, dict):
        print("FYERS error code:", response.get("code"))
        print("FYERS message:", response.get("message"))
