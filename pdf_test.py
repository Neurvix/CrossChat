import os
from langchain_community.document_loaders import PyPDFLoader

# Step A: Point to the exact shelf (folder) where our raw data is stored
DATA_FOLDER = "./data"

print(f"Looking for PDF files inside: {DATA_FOLDER}")

# Step B: Get a list of all files inside that folder
all_files = os.listdir(DATA_FOLDER)

# Step C: Pick out only the files that end with '.pdf'
pdf_files = [f for f in all_files if f.lower().endswith('.pdf')]

if not pdf_files:
    print("Warning: No PDF files found! Please drop 2-3 PDFs into your 'data' folder.")
else:
    print(f"Found {len(pdf_files)} PDF file(s): {pdf_files}")
    
    # Step D: Grab the first PDF on the shelf to test our document shredder
    target_pdf = os.path.join(DATA_FOLDER, pdf_files[0])
    print(f"\nShredding and loading: {target_pdf}...")
    
    # Step E: Use PyPDFLoader to read the file page by page
    loader = PyPDFLoader(target_pdf)
    pages = loader.load()
    
    # Step F: Print out the results of our hard work
    print("\n--- SNEAK PEEK OF SHREDDED PDF ---")
    print(f"Total pages processed: {len(pages)}")
    if len(pages) > 0:
        print(f"First 300 characters of Page 1:\n")
        print(pages[0].page_content[:300])
    print("----------------------------------\n")
    print("PDF loader test completed successfully!")