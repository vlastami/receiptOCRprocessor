import os
import re
import math
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation, getcontext
from typing import List, Dict, Tuple, Union

import pandas as pd
from transformers import (
    XLMRobertaTokenizerFast,
    XLMRobertaForTokenClassification,
    pipeline,
)

# === CONFIG ==================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
from pathlib import Path
CKPT = Path("checkpoint-epoch-8") 
TXT_DIR = SCRIPT_DIR
TARGET_FILE = "nn.txt"
EXCEL_DIR = SCRIPT_DIR
WINDOW = 20                 # max tokens to scan after product
TOL = 0.05                  # tolerance for total comparison

# ============================================================================

# Structured logging configuration
logging.basicConfig(
    level=logging.INFO, 
    format="%(asctime)s %(levelname)s %(message)s"
)
logger = logging.getLogger(__name__)

# Decimal configuration for precise monetary calculations
getcontext().prec = 9

# Create Excel directory if it doesn't exist
os.makedirs(EXCEL_DIR, exist_ok=True)

# Load tokenizer and model for Named Entity Recognition
tok = XLMRobertaTokenizerFast.from_pretrained(CKPT)
mdl = XLMRobertaForTokenClassification.from_pretrained(CKPT)
ner = pipeline("ner", model=mdl, tokenizer=tok, aggregation_strategy="simple")


@dataclass
class ProductRow:
    """Represents a product row extracted from the receipt"""
    prodotto: str
    qty: str = ""
    peso: str = ""
    prezzo: str = ""
    
    def get_total(self) -> Decimal:
        """
        Calculate total for this row (price * quantity)
        Returns: Decimal of total for this row
        """
        price = parse_price_to_decimal(self.prezzo)
        qty = int(self.qty) if self.qty and self.qty.isdigit() else 1
        return price * qty
    
    def to_dict(self) -> Dict[str, str]:
        """Convert to dictionary for pandas compatibility"""
        return {
            'prodotto': self.prodotto,
            'qty': self.qty,
            'peso': self.peso,
            'prezzo': self.prezzo
        }


# --------------------------- utility & cleaning ------------------------------
def join_tokens(tokens: List[Union[Dict, str]]) -> str:
    """
    Use native XLM-RoBERTa tokenizer to recompose sub-word BPE
    Args:
        tokens: List of tokens (dict with 'word' or strings)
    Returns:
        Recomposed and cleaned string
    """
    words = []
    for token in tokens:
        if isinstance(token, dict):
            words.append(token["word"])
        else:
            words.append(token)
    
    return tok.convert_tokens_to_string(words).strip()


def parse_decimal(num_str: str) -> Decimal:
    """
    Convert numeric string to Decimal for precise calculations.
    
    Args:
        num_str: Numeric string (e.g. "32,90" or "32.90")  
    Returns:
        Decimal of value, 0 if conversion fails
    """
    try:
        return Decimal(num_str.replace(",", "."))
    except InvalidOperation:
        return Decimal(0)


def parse_price_to_decimal(price_str: str) -> Decimal:
    """
    Convert price string to Decimal for precise calculations.
    Wrapper for compatibility with existing code.
    
    Args:
        price_str: Price string (e.g. "13,90" or "13.90")
    Returns:
        Decimal of price, 0 if conversion fails
    """
    if not price_str:
        return Decimal(0)
    try:
        return parse_decimal(price_str)
    except:
        logger.warning(f"Unable to convert price: {price_str}")
        return Decimal(0)


def extract_price_candidates_from_text(raw: str) -> List[Decimal]:
    """
    Extract all price-like numbers from noisy token (even if there are more
    than one like "1,33\n32,90") and convert to Decimal.
    
    Args:
        raw: Raw text that may contain multiple prices
    Returns:
        List of Decimal with all found price candidates
    """
    # Normalize newlines/strange spaces
    cleaned = raw.replace("\n", " ").replace(" ", "")
    matches = re.findall(r"\d+[.,]\d{1,2}", cleaned)
    candidates = [parse_decimal(m) for m in matches if parse_decimal(m) > 0]
    return candidates

def ner_full(text, max_len=512, stride=128):
    """
    Perform NER on full text by splitting into overlapping windows and realign
    start/end in original text, then deduplicate identical entities.
    """
    encoding = tok(
        text,
        return_offsets_mapping=True,
        truncation=True,
        max_length=max_len,
        return_overflowing_tokens=True,
        stride=stride,
    )
    all_ents = []
    for i in range(len(encoding["input_ids"])):
        offsets = encoding["offset_mapping"][i]  # list of (start,end) in original text
        # determine exact char span of chunk (excluding special tokens)
        valid_idxs = [j for j, (s, e) in enumerate(offsets) if not (s == 0 and e == 0)]
        if not valid_idxs:
            continue
        chunk_start = offsets[valid_idxs[0]][0]
        chunk_end = offsets[valid_idxs[-1]][1]
        chunk_text = text[chunk_start:chunk_end]
        ents_chunk = ner(chunk_text)
        for ent in ents_chunk:
            ent_adj = ent.copy()
            ent_adj["start"] = ent["start"] + chunk_start
            ent_adj["end"] = ent["end"] + chunk_start
            all_ents.append(ent_adj)

    # Deduplicate/merge: keep only highest confidence for (start,end,entity_group)
    merged = {}
    for ent in all_ents:
        key = (ent["start"], ent["end"], ent["entity_group"])
        if key not in merged or ent.get("score", 0) > merged[key].get("score", 0):
            merged[key] = ent
    result = list(merged.values())
    result.sort(key=lambda e: e["start"])
    return result


def choose_best_price(candidates: List[Decimal]) -> Decimal:
    """
    Heuristic to choose best price among multiple candidates.
    If there's a much larger candidate (e.g. >5) compared to small one, 
    assume it as price; otherwise take maximum.
    
    Args:
        candidates: List of price candidates in Decimal
    Returns:
        Best selected price or 0
    """
    if not candidates:
        return Decimal(0)
    if len(candidates) == 1:
        return candidates[0]
    
    # Separate small vs large (adjustable threshold)
    small = [c for c in candidates if c < Decimal("5")]
    large = [c for c in candidates if c >= Decimal("5")]
    
    if large:
        return max(large)  # Prefer larger price if available
    return max(candidates)  # Fallback


def format_price(p: Decimal) -> str:
    """
    Format Decimal as price with Italian comma and 2 decimals.
    
    Args:
        p: Price in Decimal
    Returns:
        Formatted string (e.g. "32,90")
    """
    # Round to 2 decimals and use comma
    quantized = p.quantize(Decimal("0.01"))
    s = f"{quantized}".replace(".", ",")
    return s


def normalize_product_name(name: str) -> str:
    """
    Normalize product name removing residual weight/quantity but preserving legitimate numbers
    Args:
        name: Raw product name
    Returns:
        Clean product name
    """
    if not name:
        return ""
    
    # Remove residual weight/quantity like "130g", "100g", "2x" but preserve other numbers
    name = re.sub(r'\b\d+[.,]?\d*\s*(g|kg|ml|l|x)\b', '', name, flags=re.I)
    name = re.sub(r'\b\d+x\b', '', name, flags=re.I)
    
    # Remove multiple spaces and hyphens
    return ' '.join(name.split()).strip()


def is_valid_price(text: str) -> bool:
    """
    Filter valid prices BEFORE processing them.
    Exclude discounts (-), unit prices (/kg), strange concatenations.
    
    Args:
        text: Text to verify
    Returns:
        True if price is valid
    """
    if not text:
        return False
        
    # Remove spaces for analysis
    clean_text = text.replace(" ", "")
    
    # EXCLUDE: negative prices/discounts
    if "-" in clean_text:
        return False
    
    # EXCLUDE: unit prices
    if re.search(r"/(?:kg|ks|g|l|ml)", clean_text, re.I):
        return False
    
    # EXCLUDE: strange concatenations (more than 4 decimal digits)
    if re.search(r"\d+[.,]\d{5,}", clean_text):
        return False
    
    # EXCLUDE: text that doesn't contain digits with comma/dot
    if not re.search(r"\d+[.,]\d+", clean_text):
        return False
    
    # EXCLUDE: multiple price concatenations
    price_matches = re.findall(r"\d+[.,]\d+", clean_text)
    if len(price_matches) > 1:
        return False
    
    return True


def clean_price(text: str) -> str:
    """
    Extract and normalize price from text.
    
    Args:
        text: Text containing price
    Returns:
        Normalized price with comma as decimal separator
    """
    if not text:
        return ""
    
    clean_text = text.replace(" ", "")
    
    # Find first valid price
    m = re.search(r"(\d+[.,]\d+)", clean_text)
    return m.group(1).replace(".", ",") if m else ""


def clean_weight(text: str) -> str:
    """
    Extract and normalize weight from token with unit recognition.
    Supports multipliers like "2×70 ks", "2x70g".
    
    Args:
        text: Text containing weight
    Returns:
        Normalized weight (e.g. "2x70g", "0,698kg")
    """
    if not text:
        return ""
    
    # Pattern for weight with multiplier: "2×70 ks", "2x70g", etc.
    mult_pattern = r"(\d+)\s*[x]\s*(\d+[.,]?\d*)\s*(kg|g|ml|l|ks)"
    mult_match = re.search(mult_pattern, text, flags=re.I)
    if mult_match:
        qty, amount, unit = mult_match.groups()
        return f"{qty}x{amount}{unit.lower()}"
    
    # Explicit separation on asterisk
    if "*" in text and re.search(r"(kg|g|ml|l)", text, flags=re.I):
        peso_match = re.search(r"(\d+[.,]?\d*\s?(kg|g|ml|l))", text, flags=re.I)
        if peso_match:
            return peso_match.group(1).replace(" ", "").lower()
    
    # Main pattern: number + unit (including ks)
    m = re.search(r"(\d+[.,]?\d*)\s*(kg|g|ml|l|ks)", text, flags=re.I)
    if m:
        number = m.group(1)
        unit = m.group(2).lower()
        return f"{number}{unit}"
    
    # Unit only
    m = re.search(r"(kg|g|ml|l|ks)$", text.strip(), flags=re.I)
    if m:
        return m.group(1).lower()
    
    return ""


def clean_qty(text: str) -> str:
    """
    Extract quantity considering multipliers.
    
    Args:
        text: Text containing quantity
    Returns:
        Extracted quantity
    """
    if not text:
        return ""
    
    # Pattern for multiplier: "2×", "3x", etc.
    mult_match = re.search(r"(\d+)\s*[x]", text)
    if mult_match:
        return mult_match.group(1)
    
    # Normal pattern: first number
    m = re.search(r"\d+", text)
    return m.group(0) if m else ""


def is_time(txt: str) -> bool:  
    """
    Check if text is in time format HH:MM[:SS] with mandatory colons.
    
    Args:
        txt: Text to verify
    Returns:
        True if valid time format
    """
    return bool(re.fullmatch(r"\d{1,2}:\d{2}(:\d{2})?", txt))


def is_date(txt: str) -> bool:
    """
    Check if text is in date format.
    
    Args:
        txt: Text to verify
    Returns:
        True if valid date format
    """
    patt_num = r"\d{1,2}[./]\d{1,2}[./]\d{2,4}"
    patt_txt = r"\d{1,2}\s?[A-Za-z]{3,}"
    return bool(re.fullmatch(patt_num, txt) or re.fullmatch(patt_txt, txt))


def calculate_entity_distance(ent1_idx: int, ent2_idx: int) -> int:
    """
    Calculate distance between two entities.
    
    Args:
        ent1_idx: First entity index
        ent2_idx: Second entity index
    Returns:
        Absolute distance between entities
    """
    return abs(ent1_idx - ent2_idx)


def has_corresponding_product(ent_idx: int, ents: List[Dict], window_size: int | None = None) -> bool:
    if window_size is None:
        window_size = WINDOW
    start = max(0, ent_idx - window_size)
    end = min(len(ents), ent_idx + window_size)
    closest_distance = float('inf')
    found_product = False
    for i in range(start, end):
        if ents[i]["entity_group"] == "B_PROD":
            distance = calculate_entity_distance(ent_idx, i)
            if distance < closest_distance:
                closest_distance = distance
                found_product = True
    return found_product



def extract_total_from_raw_text(raw_text: str) -> str:
    """
    Search for total in specific lines: "Celková", "PRODEJ", "Celkem".
    
    Args:
        raw_text: Complete receipt text
    Returns:
        Extracted total or empty string
    """
    patterns = [
        r"^(Celková|PRODEJ).+?(\d+[.,]\d+)",
        r"(?:Celkem|Total):?\s*(?:Kč)?\s*(\d+[.,]\d+)",
        r"(?:Celkem|Total)\s+(\d+[.,]\d+)",
    ]
    
    for pattern in patterns:
        m = re.search(pattern, raw_text, flags=re.I | re.M)
        if m:
            for group in reversed(m.groups()):
                if group and re.match(r"\d+[.,]\d+", group):
                    return group.replace(".", ",")
    return ""


def reconcile_totals(extracted: Decimal, computed: Decimal, tolerance: float) -> Tuple[bool, Decimal]:
    """
    Compare extracted vs computed total and check if within tolerance.
    
    Args:
        extracted: Total extracted from receipt
        computed: Total computed by summing products
        tolerance: Acceptable relative tolerance (e.g. 0.05 = 5%)
    Returns:
        Tuple (discrepancy_found, absolute_difference)
    """
    if extracted == 0:
        return False, computed  # nothing to compare
    
    diff = abs(extracted - computed)
    relative_diff = diff / extracted
    
    if relative_diff > Decimal(str(tolerance)):
        logger.warning(f"Discrepancy found! Extracted: {extracted}, Computed: {computed}, Diff: {diff}")
        return True, diff
    
    return False, diff


def format_entities_with_text(text: str, entities: List[Dict]) -> str:
    """
    Format original text showing recognized entities with their tags.
    
    Args:
        text: Original text
        entities: NER entity list
    Returns:
        Formatted text with visible tags
    """
    result = []
    last_end = 0
    
    for ent in entities:
        start = ent['start']
        end = ent['end']
        
        # Add text before entity
        if start > last_end:
            result.append(text[last_end:start])
        
        # Add entity with its tag
        entity_text = text[start:end]
        result.append(f"[{entity_text}|{ent['entity_group']}]")
        
        last_end = end
    
    # Add remaining text
    if last_end < len(text):
        result.append(text[last_end:])
    
    return "".join(result)


def extract_product_name(ents: List[Dict], start_idx: int) -> Tuple[List[Dict], int]:
    """
    Extract complete product name starting from B_PROD.
    
    Args:
        ents: Entity list
        start_idx: B_PROD entity index
    Returns:
        Tuple (product_tokens, next_index)
    """
    prod_tokens = [ents[start_idx]]
    j = start_idx + 1
    
    while j < len(ents):
        tag = ents[j]["entity_group"]
        word = ents[j]["word"]
        
        if tag == "I_PROD":
            prod_tokens.append(ents[j])
            j += 1
        elif tag == "O" and word.strip() in [" ", "▁", ".", "-"]:
            if j + 1 < len(ents) and ents[j + 1]["entity_group"] == "I_PROD":
                prod_tokens.append(ents[j])
                j += 1
            else:
                break
        else:
            break
    
    return prod_tokens, j


def extract_weight_from_entities(ents: List[Dict], start_idx: int, end_idx: int) -> str:
    """
    Extract weight from specified entity range.
    
    Args:
        ents: Entity list
        start_idx: Search start index
        end_idx: Search end index
    Returns:
        Extracted and normalized weight
    """
    weight = ""
    
    for k in range(start_idx, end_idx):
        tag = ents[k]["entity_group"]
        raw = ents[k]["word"]
        
        if tag == "B_WEIGHT" and not weight:
            weight_cleaned = clean_weight(raw)
            if weight_cleaned:
                weight = weight_cleaned
        
        elif tag == "I_WEIGHT" and not weight:
            unit_match = re.search(r"(kg|g|ml|l|ks)", raw, flags=re.I)
            if unit_match and k > 0:
                prev_token = ents[k - 1]
                if prev_token["entity_group"] in ["B_WEIGHT", "O"]:
                    number_match = re.search(r"(\d+[.,]?\d*)", prev_token["word"])
                    if number_match:
                        weight = f"{number_match.group(1)}{unit_match.group(1).lower()}"
    
    return weight


def extract_quantity_from_entities(ents: List[Dict], start_idx: int, end_idx: int) -> str:
    """
    Extract quantity from specified entity range.
    
    Args:
        ents: Entity list
        start_idx: Search start index
        end_idx: Search end index
    Returns:
        Extracted quantity
    """
    qty = ""
    
    for k in range(start_idx, end_idx):
        tag = ents[k]["entity_group"]
        raw = ents[k]["word"]
        
        if tag == "B_QTY" and not qty:
            qty_cleaned = clean_qty(raw)
            if qty_cleaned:
                qty = qty_cleaned
        
        elif tag == "I_QTY" and not qty:
            mult_match = re.search(r"(\d+)\s*[x]", raw)
            if mult_match:
                qty = mult_match.group(1)
            elif re.search(r"^\d+$", raw.strip()):
                qty = raw.strip()
    
    return qty


def extract_price_candidates(ents: List[Dict], start_idx: int, end_idx: int) -> List[Tuple[str, float, str]]:
    """
    IMPROVED: Extract all valid price candidates from specified range.
    Also handles multiple prices in same token (e.g. "1,33\n32,90").
    
    Args:
        ents: Entity list
        start_idx: Search start index
        end_idx: Search end index
    Returns:
        List of tuples (price, confidence, type)
    """
    valid_prices = []
    
    for k in range(start_idx, end_idx):
        tag = ents[k]["entity_group"]
        raw = ents[k]["word"]
        confidence = ents[k].get("score", 0.0)
        
        if tag == "B_PRICE":
            # Check correspondence with product
            if not has_corresponding_product(k, ents, window_size=WINDOW):
                continue
            
            # NEW: Handle multiple prices in token
            price_candidates_from_token = extract_price_candidates_from_text(raw)
            
            if price_candidates_from_token:
                # Choose best price from token
                best_price_decimal = choose_best_price(price_candidates_from_token)
                if best_price_decimal > 0:
                    best_price_str = format_price(best_price_decimal)
                    valid_prices.append((best_price_str, confidence, "multi_candidate"))
                continue
            
            # Fallback: original logic for compatibility
            if "*" in raw and re.search(r"(kg|g|ml|l)", raw, flags=re.I):
                parts = raw.split("*")
                if len(parts) == 2:
                    price_part = parts[1].strip()
                    if is_valid_price(price_part):
                        cleaned = clean_price(price_part)
                        if cleaned:
                            valid_prices.append((cleaned, confidence, "asterisk"))
                continue
            
            # Normal single price
            if is_valid_price(raw):
                cleaned = clean_price(raw)
                if cleaned:
                    valid_prices.append((cleaned, confidence, "normal"))
    
    return valid_prices


def resolve_best_price(price_candidates: List[Tuple[str, float, str]]) -> str:
    """
    Select best price among candidates based on confidence.
    
    Args:
        price_candidates: List of tuples (price, confidence, type)
    Returns:
        Best selected price or empty string
    """
    if not price_candidates:
        return ""
    
    # Sort by confidence (highest first)
    price_candidates.sort(key=lambda x: x[1], reverse=True)
    return price_candidates[0][0]  # Take highest confidence


def create_excel_output(name: str, header: Dict[str, str], rows: List[ProductRow]) -> str:
    """
    Create Excel file with data extracted from receipt WITHOUT total row.
    Handle permission errors by generating alternative file names.
    """
    from openpyxl import Workbook
    from openpyxl.styles import Font

    base_name = os.path.splitext(name)[0]

    for attempt in range(5):
        if attempt == 0:
            excel_filename = f"{base_name}_receipt_data.xlsx"
        else:
            excel_filename = f"{base_name}_receipt_data_{attempt}.xlsx"

        excel_path = os.path.join(EXCEL_DIR, excel_filename)

        try:
            wb = Workbook()
            ws = wb.active
            ws.title = "Receipt_Data"

            # Header Information
            header_data = [
                ['Store Name', header.get('Store', '')],
                ['Address', header.get('Country', '')],
                ['City', header.get('City', '')],
                ['Date', header.get('Date', '')],
                ['Time', header.get('Time', '')]
            ]
            for i, (label, value) in enumerate(header_data, start=1):
                ws.cell(row=i, column=1, value=label)
                ws.cell(row=i, column=2, value=value)

            header_row = len(header_data) + 2  # product headers

            # Product table headers
            product_headers = ['Product', 'Quantity', 'Weight', 'Price']
            for col_idx, header_name in enumerate(product_headers, start=1):
                ws.cell(row=header_row, column=col_idx, value=header_name)

            # Product data
            current_row = header_row + 1
            for row in rows:
                row_dict = row.to_dict()
                ws.cell(row=current_row, column=1, value=row_dict['prodotto'])
                ws.cell(row=current_row, column=2, value=row_dict['qty'])
                ws.cell(row=current_row, column=3, value=row_dict['peso'])
                ws.cell(row=current_row, column=4, value=row_dict['prezzo'])
                current_row += 1

            # Formatting
            bold_font = Font(bold=True)
            for i in range(1, len(header_data) + 1):
                ws.cell(row=i, column=1).font = bold_font
            for col_idx in range(1, len(product_headers) + 1):
                ws.cell(row=header_row, column=col_idx).font = bold_font

            # Autofit columns (approximation)
            for column in ws.columns:
                max_length = 0
                column_letter = column[0].column_letter
                for cell in column:
                    if cell.value is None:
                        continue
                    try:
                        length = len(str(cell.value))
                        if length > max_length:
                            max_length = length
                    except:
                        pass
                adjusted_width = min(max_length + 2, 50)
                ws.column_dimensions[column_letter].width = adjusted_width

            wb.save(excel_path)
            logger.info(f"Excel file created: {excel_path}")
            return excel_path

        except PermissionError as e:
            logger.warning(f"Attempt {attempt + 1} failed due to permissions: {e}")
            if attempt == 4:
                logger.error(f"Unable to create Excel after 5 attempts: {e}")
                raise
            continue
        except Exception as e:
            logger.error(f"Error creating Excel: {e}")
            raise

    return ""



def extract_header_with_gaps(ents: List[Dict], tag_prefix: str, max_gap: int = 8) -> str:
    """
    Extract and recompose text for specific tag even if separated by gaps.
    MODIFIED: Always add spaces between tokens to avoid merging.
    
    Args:
        ents: NER entity list
        tag_prefix: Tag prefix to search (e.g. "STORE", "CITY")
        max_gap: Maximum gap of non-matching tokens to tolerate
    Returns:
        Recomposed string with appropriate spaces
    """
    b_tag = f"B_{tag_prefix}"
    i_tag = f"I_{tag_prefix}"
    text_parts = []
    
    i = 0
    while i < len(ents):
        if ents[i]["entity_group"] == b_tag:
            # Start new sequence
            current_parts = [ents[i]["word"]]
            j = i + 1
            gap_count = 0
            
            while j < len(ents) and gap_count <= max_gap:
                current_tag = ents[j]["entity_group"]
                current_word = ents[j]["word"]
                
                if current_tag == i_tag:
                    # Matching token found - add with space
                    current_parts.append(current_word)
                    gap_count = 0
                    j += 1
                elif current_tag == b_tag:
                    # New B_TAG found, stop this sequence
                    break
                elif current_tag == "O" and current_word.strip() in [" ", "▁", ".", "-", ":", ","]:
                    # Connector token, continue
                    j += 1
                    gap_count += 1
                else:
                    # Different token, count as gap
                    j += 1
                    gap_count += 1
            
            # Join tokens of this sequence with spaces
            sequence_text = " ".join(part.strip() for part in current_parts if part.strip())
            if sequence_text:
                text_parts.append(sequence_text)
            i = j
        else:
            i += 1
    
    # Join all sequences with spaces
    return " ".join(text_parts)


def extract_header(ents: List[Dict], raw_text: str) -> Dict[str, str]:
    """
    IMPROVED: Extract header information aggregating separated but nearby tokens.
    
    Args:
        ents: NER entity list
        raw_text: Original text for fallback
    Returns:
        Dictionary with header information
    """
    out = defaultdict(str)
    tags_mapping = {"STORE": "Store", "CITY": "City", "COUNTRY": "Country", "DATE": "Date", "TIME": "Time"}
    
    # Extract aggregated tokens for STORE and CITY with gap and space handling
    for tag_prefix in ["STORE", "CITY"]:
        text = extract_header_with_gaps(ents, tag_prefix, max_gap=8)
        if text:
            if tag_prefix == "STORE":
                text = text.rstrip(":.")
            text = re.sub(r"\s+", " ", text).strip()
            if text:
                out[tags_mapping[tag_prefix]] = text
    
    # Extract other tags with normal logic
    for tag_prefix in ["COUNTRY", "DATE", "TIME"]:
        b_tag = f"B_{tag_prefix}"
        i_tag = f"I_{tag_prefix}"
        
        for i, ent in enumerate(ents):
            if ent["entity_group"] == b_tag and tags_mapping[tag_prefix] not in out:
                tokens = [ent]
                j = i + 1
                
                while j < len(ents):
                    current_tag = ents[j]["entity_group"]
                    current_word = ents[j]["word"]
                    
                    if current_tag == i_tag:
                        tokens.append(ents[j])
                        j += 1
                    elif current_tag == "O" and current_word.strip() in [" ", "▁", ".", "-", ":"]:
                        if j + 1 < len(ents) and ents[j + 1]["entity_group"] == i_tag:
                            tokens.append(ents[j])
                            j += 1
                        else:
                            break
                    else:
                        break
                
                joined = join_tokens(tokens)
                joined = re.sub(r"\s+", " ", joined).strip()
                
                if joined:
                    out[tags_mapping[tag_prefix]] = joined
                    break

    # Fallback for date and time from raw text
    if not out["Date"] or not is_date(out["Date"]):
        m = re.search(r"\d{1,2}[./]\d{1,2}[./]\d{2,4}", raw_text)
        if m:
            out["Date"] = m.group(0)
    
    if not out["Time"] or not is_time(out["Time"]):
        m = re.search(r"\d{1,2}:\d{2}(:\d{2})?", raw_text)
        if m:
            out["Time"] = m.group(0)

    return out


def filter_short_product_names(rows: List[ProductRow]) -> List[ProductRow]:
    """
    POST-PROCESSING: Empty product names with less than 3 alphabetic letters.
    Row is kept but product name is emptied.
    
    Args:
        rows: Original product row list
    Returns:
        Row list with filtered product names
    """
    for row in rows:
        if row.prodotto:
            # Count only alphabetic characters
            letter_count = len(re.findall(r'[a-zA-Z]', row.prodotto))
            if letter_count < 3:
                logger.debug(f"Too short product removed: '{row.prodotto}' ({letter_count} letters)")
                row.prodotto = ""
    
    return rows


def remove_duplicate_rows(rows: List[ProductRow]) -> List[ProductRow]:
    """
    POST-PROCESSING: Remove duplicate rows identical in all fields.
    
    Args:
        rows: Product row list with potential duplicates
    Returns:
        Row list without duplicates
    """
    seen = set()
    unique_rows = []
    
    for row in rows:
        # Create tuple with all fields for comparison
        row_signature = (row.prodotto, row.qty, row.peso, row.prezzo)
        
        if row_signature not in seen:
            seen.add(row_signature)
            unique_rows.append(row)
        else:
            logger.debug(f"Duplicate row removed: {row.prodotto} | {row.qty} | {row.peso} | {row.prezzo}")
    
    if len(rows) != len(unique_rows):
        logger.info(f"Removed {len(rows) - len(unique_rows)} duplicate rows")
    
    return unique_rows


def apply_post_processing(rows: List[ProductRow]) -> List[ProductRow]:
    """
    Apply all post-processing filters to extracted rows.
    
    Args:
        rows: Raw product rows
    Returns:
        Post-processed product rows
    """
    logger.debug("Applying post-processing...")
    
    # 1. Filter products with too short names
    rows = filter_short_product_names(rows)
    
    # 2. Remove duplicate rows
    rows = remove_duplicate_rows(rows)
    
    logger.debug("Post-processing completed")
    return rows


def build_rows(ents: List[Dict], raw_text: str) -> List[ProductRow]:
    """
    Build product rows with improved handling using separate functions.
    
    Args:
        ents: NER entity list
        raw_text: Original text
    Returns:
        List of post-processed ProductRow
    """
    rows = []
    idx_prods = [i for i, e in enumerate(ents) if e["entity_group"] == "B_PROD"]

    for p_i, idx in enumerate(idx_prods):
        # Extract product name
        prod_tokens, _ = extract_product_name(ents, idx)

        # Define reduced search window
        next_prod_idx = idx_prods[p_i + 1] if p_i + 1 < len(idx_prods) else len(ents)
        search_end = min(idx + 1 + WINDOW, next_prod_idx)

        # Extract components using separate functions
        weight = extract_weight_from_entities(ents, idx + 1, search_end)
        qty = extract_quantity_from_entities(ents, idx + 1, search_end)
        price_candidates = extract_price_candidates(ents, idx + 1, search_end)
        price = resolve_best_price(price_candidates)

        # Check validity and create row
        if not price:
            continue
        
        prodotto_nome = join_tokens(prod_tokens).strip()
        prodotto_nome = normalize_product_name(prodotto_nome)
        
        row = ProductRow(
            prodotto=prodotto_nome,
            qty=qty,
            peso=weight,
            prezzo=price
        )
        rows.append(row)
    
    # Apply post-processing
    rows = apply_post_processing(rows)
    
    return rows


def find_total(ents: List[Dict], rows: List[ProductRow], raw_text: str) -> Tuple[str, str, bool]:
    """
    Find total and calculate provisional with tolerance check.
    
    Args:
        ents: NER entity list
        rows: Product row list
        raw_text: Original text
    Returns:
        Tuple (extracted_total, provisional_total, discrepancy_found)
    """
    # Search for total in specific lines
    raw_total = extract_total_from_raw_text(raw_text)
    if raw_total:
        # Calculate provisional and check tolerance
        computed_total = sum(row.get_total() for row in rows)
        extracted_decimal = parse_price_to_decimal(raw_total)
        
        discrepancy, diff = reconcile_totals(extracted_decimal, computed_total, TOL)
        
        return raw_total, "", discrepancy
    
    # Search in B_TOTAL tags
    for e in ents:
        if e["entity_group"] == "B_TOTAL":
            val = clean_price(e["word"])
            if val:
                # Check tolerance here too
                computed_total = sum(row.get_total() for row in rows)
                extracted_decimal = parse_price_to_decimal(val)
                
                discrepancy, diff = reconcile_totals(extracted_decimal, computed_total, TOL)
                
                return val, "", discrepancy

    # Calculate only provisional
    computed_total = sum(row.get_total() for row in rows)
    if computed_total > 0:
        provisional = str(computed_total).replace(".", ",")
        return "", provisional, False
    
    return "", "", False


# ============================= main loop ====================================
def main():
    """
    SIMPLIFIED: Process file specified in TARGET_FILE configuration.
    """
    logger.info(f"Starting file processing: {TARGET_FILE}")
    
    # Check if file exists
    file_path = os.path.join(TXT_DIR, TARGET_FILE)
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        logger.error(f"File not found: {file_path}")
        return
    
    logger.info(f"Processing: {TARGET_FILE}")
    
    try:
        # Read and process file
        with open(file_path, encoding="utf-8") as f:
            text = f.read()
        
        ents = ner_full(text)
        rows = build_rows(ents, text)
        header = extract_header(ents, text)
        total, total_provisional, discrepancy = find_total(ents, rows, text)

        print(f"\n*** {TARGET_FILE} ***")
        print("=" * 70)
        
        print("ORIGINAL TEXT:")
        print("-" * 50)
        print(text)
        print("-" * 50)
        print()
        
        print("TEXT WITH NER TAGS:")
        print("-" * 50)
        tagged_text = format_entities_with_text(text, ents)
        print(tagged_text)
        print("-" * 50)
        print()
        
        print("HEADER INFORMATION:")
        for key in ["Store", "City", "Country", "Date", "Time"]:
            print(f"{key}: {header.get(key, '')}")
        print()

        print("PRODUCT TABLE (after post-processing):")
        df = pd.DataFrame([row.to_dict() for row in rows])
        print(df.to_string(index=False))
        
        if total:
            print(f"\nTotal Price: {total}")
            if discrepancy:
                print("WARNING: Discrepancy beyond tolerance detected!")
        elif total_provisional:
            print(f"\nTotal Price: ")
            print(f"Provisional Price: {total_provisional}")
        else:
            print(f"\nTotal Price: ")
        
        print("=" * 70)
        
        # Create Excel (without total)
        excel_path = create_excel_output(TARGET_FILE, header, rows)
        print(f"Excel file saved: {excel_path}")
        print()
        
        logger.info(f"Processing of {TARGET_FILE} completed successfully!")
        
    except Exception as e:
        logger.error(f"Error processing {TARGET_FILE}: {e}")
        print(f"Error during processing: {e}")


if __name__ == "__main__":
    main()