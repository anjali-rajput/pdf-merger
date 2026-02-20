import subprocess
import sys
import os
import pickle
import tempfile
import shutil
import atexit
import io

# ========== ⚙️ Ensure pip and install required packages ==========
def ensure_pip():
    try:
        subprocess.check_call([sys.executable, "-m", "ensurepip", "--upgrade"])
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])
        print("✅ pip is installed and up to date.")
    except Exception as e:
        print(f"❌ Failed to ensure pip: {e}")
        sys.exit(1)


def install_packages(packages):
    for pkg in packages:
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", pkg])
        except Exception as e:
            print(f"❌ Failed to install {pkg}: {e}")
            sys.exit(1)


def setup_environment():
    ensure_pip()
    install_packages([
        "fuzzywuzzy", "python-Levenshtein", "rapidfuzz",
        "pandas", "sentence-transformers", "PyPDF2", "reportlab"
    ])


setup_environment()

# ========== 📦 Imports ==========
import pandas as pd
from fuzzywuzzy import fuzz, process as fuzzy_process
from rapidfuzz import fuzz as rapid_fuzz
from sentence_transformers import SentenceTransformer, util
from PyPDF2 import PdfReader, PdfWriter
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, Frame
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics

# ========== 🧠 Model ==========
model = SentenceTransformer('all-MiniLM-L6-v2')

# ========== 🗂️ Temporary Stores ==========
PICKLE_DIR = tempfile.mkdtemp(prefix="pdf_matcher_")
TRIM_DIR = tempfile.mkdtemp(prefix="pdf_file2_trim_")


def save_pickle(obj, name):
    with open(os.path.join(PICKLE_DIR, f"{name}.pkl"), "wb") as f:
        pickle.dump(obj, f)


def load_pickle(name):
    path = os.path.join(PICKLE_DIR, f"{name}.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"❌ Pickle not found: {name}")
    with open(path, "rb") as f:
        return pickle.load(f)


def cleanup_temp_dirs():
    for d in [PICKLE_DIR, TRIM_DIR]:
        if os.path.exists(d):
            shutil.rmtree(d, ignore_errors=True)
    print(f"\n🧹 Cleaned up temp files:\n  {PICKLE_DIR}\n  {TRIM_DIR}")


atexit.register(cleanup_temp_dirs)

# ========== 📁 Folder Collection ==========
def ask_folder_structure():
    print("\nHow are File1, File2, and File3 folders located?")
    print("1. Completely different locations")
    print("2. Sub-folders of a common parent folder")
    print("3. Sub-sub-folders under different sub-folders of a common parent")
    while True:
        choice = input("Enter 1, 2, or 3: ").strip()
        if choice in ['1', '2', '3']:
            return int(choice)
        print("❌ Invalid input.")


def get_folders(path):
    try:
        return sorted([f for f in os.listdir(path) if os.path.isdir(os.path.join(path, f))])
    except Exception as e:
        print(f"❌ Error reading folders: {e}")
        return []


def get_user_selection_from_list(prompt, items):
    print(f"\n{prompt}")
    for idx, item in enumerate(items):
        print(f"{idx + 1}. {item}")
    while True:
        choice = input("Enter number: ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(items):
            return items[int(choice) - 1]
        print("❌ Invalid choice.")


def match_folders_semantic(folders1, folders2, threshold=70):
    embeddings1 = model.encode(folders1, convert_to_tensor=True)
    embeddings2 = model.encode(folders2, convert_to_tensor=True)
    folder_matches = []
    for idx1, f1 in enumerate(folders1):
        similarities = util.cos_sim(embeddings1[idx1], embeddings2)[0]
        best_idx = int(similarities.argmax())
        best_score = float(similarities[best_idx]) * 100
        match = folders2[best_idx]
        if best_score < threshold:
            print(f"\n⚠️ Low-confidence match: {f1} ⟷ {match} ({int(best_score)})")
            print("1. Accept")
            print("2. Manually enter match")
            user_choice = input("Choose 1 or 2: ").strip()
            if user_choice == '2':
                match = input(f"Enter correct match for '{f1}': ").strip()
        folder_matches.append((f1, match))
    return folder_matches


def run_folder_collection():
    strategy = ask_folder_structure()
    file1_final, file2_final, file3_final = [], [], []

    if strategy == 1:
        f1 = input("Enter File1 folder path: ").strip('"')
        f2 = input("Enter File2 folder path: ").strip('"')
        f3 = input("Enter File3 folder path: ").strip('"')
        parent = os.path.commonpath([f1, f2, f3])
        file1_final, file2_final, file3_final = [f1], [f2], [f3]

    elif strategy == 2:
        parent = input("Enter parent folder path: ").strip('"')
        subs = get_folders(parent)
        f1 = get_user_selection_from_list("Select File1 folder:", subs)
        f2 = get_user_selection_from_list("Select File2 folder:", subs)
        f3 = get_user_selection_from_list("Select File3 folder:", subs)
        file1_final = [os.path.join(parent, f1)]
        file2_final = [os.path.join(parent, f2)]
        file3_final = [os.path.join(parent, f3)]

    elif strategy == 3:
        parent = input("Enter parent folder path: ").strip('"')
        subs = get_folders(parent)
        f1 = get_user_selection_from_list("Select File1 base folder:", subs)
        f2 = get_user_selection_from_list("Select File2 base folder:", subs)
        f3 = get_user_selection_from_list("Select File3 base folder:", subs)
        f1_path = os.path.join(parent, f1)
        f2_path = os.path.join(parent, f2)
        f3_path = os.path.join(parent, f3)
        f1_subs = get_folders(f1_path)
        f2_subs = get_folders(f2_path)
        f3_subs = get_folders(f3_path)
        matched = match_folders_semantic(f1_subs, f2_subs)
        for f1_sub, f2_sub in matched:
            file1_final.append(os.path.join(f1_path, f1_sub))
            file2_final.append(os.path.join(f2_path, f2_sub))
        for f3_sub in f3_subs:
            file3_final.append(os.path.join(f3_path, f3_sub))

    save_pickle(file1_final, "file1_folders")
    save_pickle(file2_final, "file2_folders")
    save_pickle(file3_final, "file3_folders")
    save_pickle(strategy, "strategy")
    save_pickle(parent, "parent")

# ========== 🔍 PDF Matching ==========
def list_pdfs(path):
    return sorted([f for f in os.listdir(path) if f.lower().endswith('.pdf')])


def extract_key(filename):
    name = os.path.splitext(filename)[0]
    tokens = [t for t in name.replace("-", " ").replace("_", " ").split() if len(t) > 2]
    return " ".join(tokens)


def match_files_semantic(file1_list, file2_list):
    keys1 = [extract_key(f) for f in file1_list]
    keys2 = [extract_key(f) for f in file2_list]
    emb1 = model.encode(keys1, convert_to_tensor=True)
    emb2 = model.encode(keys2, convert_to_tensor=True)
    matches = []
    for i, key in enumerate(keys1):
        sims = util.cos_sim(emb1[i], emb2)[0]
        best_idx = int(sims.argmax())
        matches.append((file1_list[i], file2_list[best_idx]))
    return matches


def review_with_fuzzy_and_rapid(f1, f2_list, emb_best):
    key1 = extract_key(f1)
    fuzzy_match, _ = fuzzy_process.extractOne(key1, f2_list, scorer=fuzz.token_sort_ratio)
    rapid_best, rapid_score = None, 0
    for f2 in f2_list:
        score = rapid_fuzz.token_sort_ratio(key1, extract_key(f2))
        if score > rapid_score:
            rapid_best, rapid_score = f2, score
    if len(set([emb_best, fuzzy_match, rapid_best])) == 3 or (fuzzy_match == rapid_best != emb_best):
        print(f"\n❓ Disagreement for {f1}")
        print(f"1. Semantic: {emb_best}")
        print(f"2. Fuzzy: {fuzzy_match}")
        print(f"3. Rapid: {rapid_best}")
        print(f"4. Manual input")
        print(f"5. Skip")
        choice = input("Choose 1–5: ").strip()
        if choice == '1':
            return emb_best
        elif choice == '2':
            return fuzzy_match
        elif choice == '3':
            return rapid_best
        elif choice == '5':
            return None
        else:
            return input("Enter correct filename: ").strip()
    return emb_best


def run_pdf_matching():
    file1_folders = load_pickle("file1_folders")
    file2_folders = load_pickle("file2_folders")
    file3_folders = load_pickle("file3_folders")
    final_rows = []
    for i in range(len(file1_folders)):
        f1_folder = file1_folders[i]
        f2_folder = file2_folders[i]
        f3_folder = file3_folders[i] if i < len(file3_folders) else file3_folders[0]
        f1_pdfs = list_pdfs(f1_folder)
        f2_pdfs = list_pdfs(f2_folder)
        f3_pdfs = list_pdfs(f3_folder)
        if not f1_pdfs or not f2_pdfs or not f3_pdfs:
            continue
        matches = match_files_semantic(f1_pdfs, f2_pdfs)
        for f1_file, emb_match in matches:
            final_f2 = review_with_fuzzy_and_rapid(f1_file, f2_pdfs, emb_match)
            final_f3 = review_with_fuzzy_and_rapid(f1_file, f3_pdfs, emb_match)
            if final_f2 and final_f3:
                final_rows.append({
                    "File1 Folder": f1_folder,
                    "File1": f1_file,
                    "File2 Folder": f2_folder,
                    "File2": final_f2,
                    "File3 Folder": f3_folder,
                    "File3": final_f3,
                })
    save_pickle(pd.DataFrame(final_rows), "matched_df")

# ========== ✂️ Extract Page Ranges A, B, C, D ==========
def extract_page_ranges():
    df = load_pickle("matched_df")
    extracted_rows = []

    for _, row in df.iterrows():
        file1_path = os.path.join(row["File1 Folder"], row["File1"])
        file2_path = os.path.join(row["File2 Folder"], row["File2"])
        file3_path = os.path.join(row["File3 Folder"], row["File3"])
        
        try:
            f1_reader = PdfReader(file1_path)
            f2_reader = PdfReader(file2_path)
            f3_reader = PdfReader(file3_path)
            
            f1_pages = len(f1_reader.pages)
            f2_pages = len(f2_reader.pages)
            f3_pages = len(f3_reader.pages)
            
            base_name = os.path.splitext(row["File1"])[0]
            
            # Part A: File1 pages 1-5 (indices 0-4)
            if f1_pages >= 5:
                writer_a = PdfWriter()
                for i in range(0, 5):
                    writer_a.add_page(f1_reader.pages[i])
                part_a_name = f"{base_name}_part_A.pdf"
                part_a_path = os.path.join(TRIM_DIR, part_a_name)
                with open(part_a_path, "wb") as f:
                    writer_a.write(f)
                print(f"✂️ Extracted Part A (pages 1-5): {part_a_name}")
            else:
                print(f"⚠️ File1 has only {f1_pages} pages, skipping Part A (needs 5)")
                continue
            
            # Part B: File2 page 1 (index 0)
            if f2_pages >= 1:
                writer_b = PdfWriter()
                writer_b.add_page(f2_reader.pages[0])
                part_b_name = f"{base_name}_part_B.pdf"
                part_b_path = os.path.join(TRIM_DIR, part_b_name)
                with open(part_b_path, "wb") as f:
                    writer_b.write(f)
                print(f"✂️ Extracted Part B (page 1): {part_b_name}")
            else:
                print(f"⚠️ File2 has no pages, skipping Part B")
                continue
            
            # Part C: File1 pages 7-10 (indices 6-9)
            if f1_pages >= 10:
                writer_c = PdfWriter()
                for i in range(6, 10):
                    writer_c.add_page(f1_reader.pages[i])
                part_c_name = f"{base_name}_part_C.pdf"
                part_c_path = os.path.join(TRIM_DIR, part_c_name)
                with open(part_c_path, "wb") as f:
                    writer_c.write(f)
                print(f"✂️ Extracted Part C (pages 7-10): {part_c_name}")
            else:
                print(f"⚠️ File1 has only {f1_pages} pages, skipping Part C (needs 10)")
                continue
            
            # Part D: File3 pages 7-9 (indices 6-8)
            if f3_pages >= 9:
                writer_d = PdfWriter()
                for i in range(6, 9):
                    writer_d.add_page(f3_reader.pages[i])
                part_d_name = f"{base_name}_part_D.pdf"
                part_d_path = os.path.join(TRIM_DIR, part_d_name)
                with open(part_d_path, "wb") as f:
                    writer_d.write(f)
                print(f"✂️ Extracted Part D (pages 7-9): {part_d_name}")
            else:
                print(f"⚠️ File3 has only {f3_pages} pages, skipping Part D (needs 9)")
                continue
            
            extracted_rows.append({
                "Base Name": base_name,
                "File1 Folder": row["File1 Folder"],
                "File1": row["File1"],
                "File2 Folder": row["File2 Folder"],
                "File2": row["File2"],
                "File3 Folder": row["File3 Folder"],
                "File3": row["File3"],
                "Part A": part_a_name,
                "Part B": part_b_name,
                "Part C": part_c_name,
                "Part D": part_d_name,
            })
            
        except Exception as e:
            print(f"❌ Failed extracting pages: {e}")
    
    save_pickle(pd.DataFrame(extracted_rows), "extracted_parts_df")


# ========== Merge Section ==========
def run_merging_parts():
    df = load_pickle("extracted_parts_df")
    strategy = load_pickle("strategy")
    parent = load_pickle("parent")
    output_folder_name = input("📁 Name for output folder: ").strip()

    for _, row in df.iterrows():
        try:
            # Load all parts
            part_a_path = os.path.join(TRIM_DIR, row['Part A'])
            part_b_path = os.path.join(TRIM_DIR, row['Part B'])
            part_c_path = os.path.join(TRIM_DIR, row['Part C'])
            part_d_path = os.path.join(TRIM_DIR, row['Part D'])
            
            reader_a = PdfReader(part_a_path)
            reader_b = PdfReader(part_b_path)
            reader_c = PdfReader(part_c_path)
            reader_d = PdfReader(part_d_path)
            
            writer = PdfWriter()
            
            # Merge A + B + C + D
            for page in reader_a.pages:
                writer.add_page(page)
            for page in reader_b.pages:
                writer.add_page(page)
            for page in reader_c.pages:
                writer.add_page(page)
            for page in reader_d.pages:
                writer.add_page(page)
            
            # Create output folder and save
            output_folder = os.path.join(parent, output_folder_name)
            os.makedirs(output_folder, exist_ok=True)
            output_filename = f"{row['Base Name']}_merged_ABCD.pdf"
            output_path = os.path.join(output_folder, output_filename)
            
            with open(output_path, "wb") as f_out:
                writer.write(f_out)
            print(f"✅ Merged (A+B+C+D): {output_filename}")
        except Exception as e:
            print(f"❌ Merge failed: {e}")

# ========== 🚀 MAIN ==========
if __name__ == "__main__":
    print(
        "\n📁 PDF Merger for 3 Files "
        "(Extract pages and merge as A+B+C+D)\n"
        + "=" * 80
    )
    run_folder_collection()
    run_pdf_matching()
    extract_page_ranges()
    run_merging_parts()
