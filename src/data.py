"""Load the TV data set and clean it into one dict per product offer.

Each product dict has the keys

    shop, title_raw, title, features, brand, specs, label

``label`` is the modelID. It is used ONLY to train the
pair classifier on the training split and to evaluate on the test split);
no representation, rule or classifier feature reads it.
"""
import json
import re

# Units are written in many ways ('55"', '55-inch', '55 inches', ...).
# Rewriting them to one form lets equal values become equal tokens.
UNIT_PATTERNS = [
    (r'(\d)\s*(?:"|”|\'\'|-inch|inches|inch| in\b)', r'\1inch'),
    (r'(\d)\s*(?:hertz|-hz| hz)', r'\1hz'),
    (r'(\d)\s*(?:pounds|lbs\.?|lb\.?)', r'\1lbs'),
    (r'(\d)\s*(?:watts?|-w\b| w\b)', r'\1w'),
    (r'(\d)\s*(?:cd/m²|cd/m\u00c2\u00b2|nits?|cdm2)', r'\1nit'),
]

# Shop names that some shops put in their titles; they say nothing about the TV.
SHOP_NAMES_IN_TITLES = ['newegg.com', 'best buy', 'bestbuy', 'thenerds.net', 'amazon.com',
                        'refurbished:', 'refurbished']

BRAND_KEYS = ('Brand', 'Brand Name')
# Brands that occur in titles but rarely or never in a 'Brand' attribute.
EXTRA_BRANDS = {'jvc', 'lg', 'rca', 'nec', 'hp', 'tcl', 'insignia', 'dynex', 'element',
                'westinghouse', 'mitsubishi', 'magnavox', 'pansonic'}
BRAND_ALIASES = {'pansonic': 'panasonic', 'sceptreinc': 'sceptre', 'lgelectronics': 'lg'}


def normalise_units(text):
    text = text.lower()
    for pattern, replacement in UNIT_PATTERNS:
        text = re.sub(pattern, replacement, text)
    return text


def clean_title(title):
    title = normalise_units(title)
    for shop_name in SHOP_NAMES_IN_TITLES:
        title = title.replace(shop_name, ' ')
    return re.sub(r'\s+', ' ', title).strip()


def load_products(path):
    """Read the JSON file (a dict modelID -> list of offers) into a flat list."""
    with open(path) as f:
        raw = json.load(f)
    products = []
    for model_id, offers in raw.items():
        for offer in offers:
            products.append({
                'shop': offer['shop'],
                'title_raw': offer['title'],
                'title': clean_title(offer['title']),
                'features': {key: normalise_units(value)
                             for key, value in offer['featuresMap'].items()},
                'label': model_id,  # gold standard only
            })
    for product, brand in zip(products, detect_brands(products)):
        product['brand'] = brand
    for product in products:
        product['specs'] = extract_specs(product)
    return products


# ----------------------------------------------------------------------- brand
def normalise_brand(name):
    name = re.sub(r'\b(electronics|inc\.?|tv)\b', '', name.lower())
    return re.sub(r'[^a-z]', '', name)


def detect_brands(products):
    """Detect the brand of every product without using labels.

    The brand vocabulary is mined from the values of the 'Brand' attributes.
    A product's brand is the first vocabulary word in its title; if the title
    contains none, the product's own 'Brand' attribute is used.
    """
    vocabulary = {normalise_brand(p['features'][key])
                  for p in products for key in BRAND_KEYS if key in p['features']}
    vocabulary = {brand for brand in vocabulary if len(brand) >= 2} | EXTRA_BRANDS

    brands = []
    for p in products:
        brand = next((word for word in re.findall(r'[a-z]+', p['title']) if word in vocabulary),
                     None)
        if brand is None:
            for key in BRAND_KEYS:
                if key in p['features']:
                    brand = normalise_brand(p['features'][key])
        brands.append(BRAND_ALIASES.get(brand, brand))
    return brands


# ----------------------------------------------------------------------- specs
def first_match(patterns, text):
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1)
    return None


def extract_specs(product):
    """screen size, vertical resolution, refresh rate and panel type
    parsed from the title and the attribute values (None if not found)."""
    title = product['title']
    everything = title + ' | ' + ' | '.join(f'{key.lower()}: {value}'
                                            for key, value in product['features'].items())
    size = first_match([r'(\d{2,3})(?:\.\d)?inch', r'screen size[^:]*: (\d{2,3})',
                        r'(\d{2,3})(?:\.\d)?"'], everything)
    resolution = first_match([r'\b(2160|1080|720|480)[pi]\b', r'x (2160|1080|768|720|480)\b',
                              r'\b(4k)\b'], everything)
    resolution = {'768': '720', '4k': '2160'}.get(resolution, resolution)
    refresh = (first_match([r'(\d{2,3})hz'], title)
               or first_match([r'refresh rate[^:]*: (\d{2,3})'], everything))
    panel_pattern = [r'\b(oled|plasma|led|lcd)\b']
    panel = first_match(panel_pattern, title) or first_match(panel_pattern, everything)
    return {'size': size, 'res': resolution, 'hz': refresh, 'panel': panel}
