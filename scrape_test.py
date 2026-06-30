import requests
from bs4 import BeautifulSoup

# Step A: Define the address of the house we want to visit
url = "https://www.crosscountry.in/"

print("Connecting to the website...")

# Step B: Knock on the door and download the HTML code of the page
response = requests.get(url)

# Step C: Check if the house opened its door successfully (Status 200 means OK)
if response.status_code == 200:
    print("Successfully connected!")
    
    # Step D: Hand the raw messy web page code over to our parser tool
    soup = BeautifulSoup(response.text, "html.parser")
    
    # Step E: Strip away code styling, headers, footers, and extract clean text
    clean_text = soup.get_text(separator="\n")
    
    # Step F: Split the text into lines, clean empty whitespace, and join them
    lines = [line.strip() for line in clean_text.splitlines() if line.strip()]
    final_output = "\n".join(lines)
    
    # Step G: Show a small sneak peek of what the scraper found
    print("\n--- SNEAK PEEK OF EXTRACTED TEXT ---")
    print(final_output[:500])  # Show only the first 500 characters
    print("------------------------------------\n")
    print("Web scraping test completed successfully!")
else:
    print(f"Failed to connect. Error code: {response.status_code}")