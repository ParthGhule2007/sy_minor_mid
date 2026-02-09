"""
Script to authenticate with Hugging Face Hub
"""

from huggingface_hub import login
import getpass

print("=" * 60)
print("Hugging Face Authentication")
print("=" * 60)
print("\n1. Go to https://huggingface.co/settings/tokens")
print("2. Create a new read-only token")
print("3. Copy the token and paste it below\n")

token = getpass.getpass("Enter your Hugging Face token (input will be hidden): ")

if token.strip():
    try:
        login(token=token.strip())
        print("\n✓ Successfully authenticated with Hugging Face!")
        print("You can now use the translation models.")
    except Exception as e:
        print(f"\n✗ Authentication failed: {e}")
else:
    print("\n✗ No token provided.")
