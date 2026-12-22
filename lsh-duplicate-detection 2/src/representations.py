"""Product representations: each turns a product into a set of tokens for MinHash.

Baselines
    msmp_plus_tokens     MSMP+ representation (Hartveld et al., 2018): model words
                         from the title plus numeric model words from attribute values.
    title_word_tokens    plain set of title words.

    rare_tokens          title words and model words that occur in at most 2% of
                         the products. Used by two classifier features and as an
                         extra baseline that is not reported in the paper.

Proposed
    model_code_shingles  map A: character 3-shingles of the model code found in
                         the title.
    spec_tokens          map B: brand, size, resolution, refresh rate, panel and
                         combinations of these; used as a fallback for pairs in
                         which at least one title has no model code.
"""
import re
from collections import Counter

# Model word of MSMP: a token that mixes letters and digits (e.g. '120hz', 'ln46b500').
TITLE_MODEL_WORD = re.compile(r'([a-zA-Z0-9]*(([0-9]+[^0-9, ]+)|([^0-9, ]+[0-9]+))[a-zA-Z0-9]*)')
# Model word of MSMP+ in attribute values: a number, optionally followed by a unit.
VALUE_MODEL_WORD = re.compile(r'^(\d+(\.\d+)?)[a-zA-Z]*$')

# Tokens that mix letters and digits but are units or generic specs, not model codes.
UNIT_TOKEN = re.compile(r'^\d+(\.\d+)?(inch|hz|p|i|k|w|nit|lbs|mm|ms|cmr|cm|hrs|x|d|th|nd|rd|st|'
                        r'gb|mb|v|a|ft|class|diag|diagonal|year|yr|mo|month|ch|bit|mp|kwh|'
                        r'channel|watt|watts|in)$')
NOT_A_CODE = {'3d', '4k', 'hd', 'hdtv', 'led', 'lcd', 'ledlcd', 'mhl', 'dlna', 'wifi', 'usb20',
              'usb', 'hdmi', 'cec', 'ps3', 'ps4', '1080p', '720p'}
CODE_LIKE_RAW_TOKEN = re.compile(r'[a-z0-9][a-z0-9\-/.]{2,}[a-z0-9]')

RARE_TOKEN_MAX_DF = 0.02
CODE_SHINGLE_SIZE = 3


def title_words(product):
    return set(re.findall(r'[a-z0-9]+(?:[.\-/][a-z0-9]+)*', product['title']))


# ------------------------------------------------------------------- baselines
def msmp_plus_tokens(product):
    tokens = {match[0] for match in TITLE_MODEL_WORD.findall(product['title'])}
    for value in product['features'].values():
        for word in value.split():
            match = VALUE_MODEL_WORD.match(word)
            if match:
                tokens.add('v:' + match.group(1))
    return tokens


def title_word_tokens(product):
    return title_words(product)


# ----------------------------------------------------------------- model codes
def canonical_code(raw_token):
    """'TC-P42X3' -> 'tcp42x3', 'UN46ES6580/F7' -> 'un46es6580'."""
    return re.sub(r'[\-.]', '', raw_token.split('/')[0])


def looks_like_code(token):
    """True for a token of 4+ characters that mixes letters and digits and is
    not a unit ('120hz'), a generic spec ('1080p') or a 'series' name."""
    return (len(token) >= 4
            and re.search(r'[a-z]', token) is not None
            and re.search(r'\d', token) is not None
            and not UNIT_TOKEN.match(token)
            and token not in NOT_A_CODE
            and 'inch' not in token
            and not token.endswith('series'))


def title_code(product):
    """The model code of a product: the longest code-like token in its title,
    or None when the title has none (15.5% of the products)."""
    best = None
    for raw in CODE_LIKE_RAW_TOKEN.findall(product['title']):
        token = canonical_code(raw)
        if looks_like_code(token) and (best is None or len(token) > len(best)):
            best = token
    return best


def all_code_candidates(product):
    """Every code-like token in the title and the attribute values. Used only
    as a classifier feature ('does one product's code occur in the other?')."""
    candidates = set()
    texts = [product['title']] + list(product['features'].values())
    for text_index, text in enumerate(texts):
        is_attribute_value = text_index > 0
        for raw in CODE_LIKE_RAW_TOKEN.findall(text):
            token = canonical_code(raw)
            if len(token) > 20 or not looks_like_code(token):
                continue
            if re.fullmatch(r'\d+x\d+(mm)?', token):  # VESA size or resolution
                continue
            # attribute values are noisier, so demand at least 2 digits and 2 letters
            if is_attribute_value and (len(re.findall(r'\d', token)) < 2
                                       or len(re.findall(r'[a-z]', token)) < 2):
                continue
            candidates.add(token)
    return candidates


def add_model_codes(products):
    for product in products:
        product['code'] = title_code(product)
        product['codes_all'] = all_code_candidates(product)


def shingles(text, k):
    """Character k-shingles of text, with '^' and '$' marking its start and end."""
    padded = f'^{text}$'
    return {padded[i:i + k] for i in range(len(padded) - k + 1)}


def model_code_shingles(product):
    if product['code'] is None:
        return set()
    return {'c:' + shingle for shingle in shingles(product['code'], CODE_SHINGLE_SIZE)}


# ---------------------------------------------------------------------- specs
def spec_tokens(product):
    specs, brand = product['specs'], product['brand']
    tokens = {f'{name}:{value}' for name, value in specs.items() if value}
    if brand:
        tokens.add('b:' + brand)
    # Combined tokens make the set more selective than single attributes:
    # two products share 'bsr:samsung:46:1080' only if all three agree.
    if brand and specs['size']:
        tokens.add(f'bs:{brand}:{specs["size"]}')
        if specs['res']:
            tokens.add(f'bsr:{brand}:{specs["size"]}:{specs["res"]}')
        if specs['hz']:
            tokens.add(f'bsh:{brand}:{specs["size"]}:{specs["hz"]}')
    return tokens


# --------------------------------------------------------------------- rarity
def rare_tokens(products, max_df=RARE_TOKEN_MAX_DF):
    """Title words and model words that occur in at most max_df of the products."""
    token_sets = [title_words(p) | msmp_plus_tokens(p) for p in products]
    document_frequency = Counter(token for tokens in token_sets for token in tokens)
    n = len(products)
    return [{t for t in tokens if document_frequency[t] / n <= max_df} for tokens in token_sets]
