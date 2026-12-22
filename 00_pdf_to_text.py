# Import Python's regular expression tools.
# We use them to find and remove the repeated "Page X of Y" footer.
import re

# Import PdfReader, which opens a PDF and lets us read its pages.
from pypdf import PdfReader

# Open the PDF file. It must be in the same folder as this script.
reader = PdfReader("your_document.pdf")

# Make an empty list. We'll add the extracted text from each page to it.
pages = []

# Go through every page in the PDF.
# enumerate(..., start=1) gives pages human-friendly numbers: 1, 2, 3...
for i, page in enumerate(reader.pages, start=1):

    # Extract selectable text from this page.
    # If the page has no extractable text, use an empty string instead.
    text = page.extract_text() or ""

    # Remove a footer such as "Page 3 of 33", then remove extra
    # whitespace from the beginning and end of the page's text.
    text = re.sub(r"Page \d+ of \d+", "", text).strip()

    # Add the page number and its text to our list.
    # The marker helps us find which PDF page the text came from.
    pages.append(f"=== PAGE {i} ===\n{text}")

# Open a new text file called case.txt.
# "w" means write mode (create the file or replace its contents).
# encoding="utf-8" supports a wide range of characters.
with open("case.txt", "w", encoding="utf-8") as f:

    # Join all page entries with a blank line between them,
    # then write the combined text into case.txt.
    f.write("\n\n".join(pages))

# Print a confirmation showing how many pages were processed.
print(f"Done: {len(pages)} pages written to case.txt")