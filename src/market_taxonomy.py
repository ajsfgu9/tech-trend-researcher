"""Shared equity/deep-tech taxonomy, entity-alias derivation, and utility helpers."""

from __future__ import annotations

import hashlib
import re

from src.security_utils import validate_ticker_symbol

DEFAULT_MARKET_TICKERS: tuple[str, ...] = ()

# Optional technical product-alias enrichment for well-known US & global tickers (NOT a discovery
# filter: any dynamically discovered public company derives aliases automatically from its name
# and industry, and gets extra product codenames here when available).
# Dual-listed companies appear under BOTH home-market and US ADR tickers so ADR dedup never drops
# curated product codenames (`hbm4`, `cowos`, `qwen`, `euv`, etc.).
TICKER_ENTITY_PROFILES: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {
    "NVDA": ("NVIDIA", ("nvidia", "blackwell", "rubin", "cuda", "nvlink", "gb200", "gb300"), ("gpu", "accelerator", "inference", "packaging")),
    "TSM": ("TSMC", ("tsmc", "cowos", "cowos-l", "cowos-s", "tsmc a16", "n2"), ("foundry", "wafer", "interposer", "packaging", "2nm")),
    "2330.TW": ("TSMC", ("tsmc", "cowos", "cowos-l", "cowos-s", "tsmc a16", "n2"), ("foundry", "wafer", "interposer", "packaging", "2nm")),
    "UMC": ("UMC", ("umc", "united microelectronics"), ("foundry", "wafer", "semiconductor")),
    "2303.TW": ("UMC", ("umc", "united microelectronics"), ("foundry", "wafer", "semiconductor")),
    "2454.TW": ("MediaTek", ("mediatek", "dimensity"), ("soc", "asic", "mobile", "ai chip")),
    "2317.TW": ("Hon Hai (Foxconn)", ("foxconn", "hon hai"), ("ai server", "gb200", "rack", "liquid cooling")),
    "ASX": ("ASE Technology", ("ase technology", "aseh"), ("osat", "advanced packaging", "cowos", "chiplet")),
    "3711.TW": ("ASE Technology", ("ase technology", "aseh"), ("osat", "advanced packaging", "cowos", "chiplet")),
    "8035.T": ("Tokyo Electron", ("tokyo electron",), ("semiconductor equipment", "etch", "deposition", "wafer")),
    "6857.T": ("Advantest", ("advantest",), ("ate", "chip testing", "hbm", "semiconductor equipment")),
    "6146.T": ("Disco", ("disco corp", "disco corporation"), ("wafer dicing", "grinding", "hbm", "packaging")),
    "6920.T": ("Lasertec", ("lasertec",), ("euv", "photomask", "inspection", "lithography")),
    "SKHY": ("SK Hynix", ("sk hynix", "hynix", "hbm4", "hbm3e"), ("hbm", "dram", "memory", "packaging")),
    "000660.KS": ("SK Hynix", ("sk hynix", "hynix", "hbm4", "hbm3e"), ("hbm", "dram", "memory", "packaging")),
    "005930.KS": ("Samsung Electronics", ("samsung electronics", "samsung foundry"), ("hbm", "dram", "foundry", "2nm")),
    "ASML": ("ASML", ("asml", "high-na", "euv", "exe:5000", "exe:5200"), ("lithography", "pellicle", "wafer", "scanner")),
    "ASML.AS": ("ASML", ("asml", "high-na", "euv", "exe:5000", "exe:5200"), ("lithography", "pellicle", "wafer", "scanner")),
    "ASM.AS": ("ASM International", ("asm international", "asmi"), ("ald", "epitaxy", "wafer", "semiconductor equipment")),
    "BESI.AS": ("BE Semiconductor", ("besi", "be semiconductor"), ("hybrid bonding", "advanced packaging", "hbm")),
    "IFX.DE": ("Infineon Technologies", ("infineon", "infineon technologies"), ("power semiconductor", "sic", "gan", "datacenter power")),
    "ENR.DE": ("Siemens Energy", ("siemens energy",), ("grid", "gas turbine", "transformer", "datacenter power")),
    "SAP": ("SAP", ("sap hana", "s/4hana", "sap joule", "sap business ai", "sap se"), ("enterprise software", "cloud", "erp", "ai")),
    "SAP.DE": ("SAP", ("sap hana", "s/4hana", "sap joule", "sap business ai", "sap se"), ("enterprise software", "cloud", "erp", "ai")),
    "STM": ("STMicroelectronics", ("stmicroelectronics", "stmicro"), ("power semiconductor", "sic", "gan", "mcu")),
    "STMPA.PA": ("STMicroelectronics", ("stmicroelectronics", "stmicro"), ("power semiconductor", "sic", "gan", "mcu")),
    "0981.HK": ("SMIC", ("smic",), ("foundry", "wafer", "semiconductor", "duv")),
    "BABA": ("Alibaba", ("alibaba", "qwen", "alicloud"), ("llm", "open-weight", "cloud", "ai")),
    "9988.HK": ("Alibaba", ("alibaba", "qwen", "alicloud"), ("llm", "open-weight", "cloud", "ai")),
    "TCEHY": ("Tencent", ("tencent", "hunyuan"), ("llm", "cloud", "ai", "inference")),
    "0700.HK": ("Tencent", ("tencent", "hunyuan"), ("llm", "cloud", "ai", "inference")),
    "BIDU": ("Baidu", ("baidu", "ernie", "kunlun", "apollo go"), ("llm", "robotaxi", "autonomous driving", "ai chip")),
    "9888.HK": ("Baidu", ("baidu", "ernie", "kunlun", "apollo go"), ("llm", "robotaxi", "autonomous driving", "ai chip")),
    "1810.HK": ("Xiaomi", ("xiaomi",), ("ev", "autonomous driving", "soc", "edge ai")),
    "MU": ("Micron", ("micron", "hbm4", "hbm3e"), ("hbm", "dram", "memory", "bandwidth")),
    "AVGO": ("Broadcom", ("broadcom", "tomahawk", "xpu"), ("asic", "custom silicon", "networking", "co-packaged optics")),
    "AMD": ("AMD", ("amd", "mi350", "mi355", "mi400", "rocm", "epyc"), ("gpu", "accelerator", "inference", "cpu")),
    "INTC": ("Intel", ("intel", "intel 18a", "intel 14a", "panther lake", "clearwater forest"), ("foundry", "backside power", "packaging", "foveros")),
    "ARM": ("Arm Holdings", ("arm holdings", "arm neoverse", "arm cortex", "arm64", "armv9"), ("cpu", "isa", "silicon", "server")),
    "ALAB": ("Astera Labs", ("astera", "astera labs", "scorpio", "aries"), ("retimer", "pcie", "ualink", "interconnect")),
    "CRDO": ("Credo Technology", ("credo", "credo technology", "hiwire"), ("aec", "serdes", "interconnect", "networking")),
    "COHR": ("Coherent", ("coherent",), ("silicon photonics", "optical transceiver", "inp laser", "co-packaged optics")),
    "LITE": ("Lumentum", ("lumentum",), ("optical transceiver", "eml laser", "photonics", "vcsel")),
    "AAOI": ("Applied Optoelectronics", ("applied optoelectronics",), ("optical transceiver", "laser", "photonics")),
    "FN": ("Fabrinet", ("fabrinet",), ("optical packaging", "transceiver", "photonics")),
    "MRVL": ("Marvell", ("marvell",), ("asic", "optical", "dsp", "co-packaged optics", "interconnect")),
    "SMCI": ("Supermicro", ("supermicro", "super micro"), ("liquid cooling", "rack", "server")),
    "VRT": ("Vertiv", ("vertiv",), ("liquid cooling", "thermal", "800v", "datacenter power")),
    "BE": ("Bloom Energy", ("bloom energy",), ("solid-oxide fuel cell", "sofc", "off-grid power", "datacenter power")),
    "GEV": ("GE Vernova", ("ge vernova",), ("gas turbine", "smr", "grid", "datacenter power")),
    "CEG": ("Constellation Energy", ("constellation energy",), ("nuclear", "datacenter power", "baseload")),
    "AMAT": ("Applied Materials", ("applied materials",), ("deposition", "etch", "wafer", "packaging")),
    "LRCX": ("Lam Research", ("lam research",), ("etch", "deposition", "wafer", "hbm")),
    "KLAC": ("KLA", ("kla",), ("metrology", "inspection", "yield", "wafer")),
    "SNPS": ("Synopsys", ("synopsys",), ("eda", "chiplet", "verification", "tape-out")),
    "CDNS": ("Cadence", ("cadence",), ("eda", "verification", "simulation", "chiplet")),
    "GOOG": ("Google", ("google", "deepmind", "tpu", "gemini", "trillium", "ironwood"), ("tpu", "ai", "quantum", "willow")),
    "GOOGL": ("Google", ("google", "deepmind", "tpu", "gemini", "trillium", "ironwood"), ("tpu", "ai", "quantum", "willow")),
    "MSFT": ("Microsoft", ("microsoft", "azure", "maia", "majorana"), ("cloud", "datacenter", "quantum", "ai")),
    "META": ("Meta", ("meta", "llama", "mtia"), ("open-weight", "ai", "datacenter", "training")),
    "AMZN": ("Amazon", ("amazon", "aws", "trainium", "inferentia", "graviton"), ("cloud", "asic", "datacenter", "inference")),
    "TSLA": ("Tesla", ("tesla", "optimus", "dojo"), ("humanoid", "robotics", "fsd", "battery")),
    "OKLO": ("Oklo", ("oklo",), ("nuclear", "smr", "reactor", "datacenter power")),
    "IONQ": ("IonQ", ("ionq",), ("quantum", "trapped-ion", "qubit")),
    "RGTI": ("Rigetti Computing", ("rigetti",), ("quantum", "superconducting", "qubit")),
    "QBTS": ("D-Wave Quantum", ("d-wave", "d-wave quantum"), ("quantum", "annealing", "qubit")),
    "RKLB": ("Rocket Lab", ("rocket lab", "neutron"), ("launch", "aerospace", "satellite", "space")),
    "CRSP": ("CRISPR Therapeutics", ("crispr therapeutics",), ("crispr", "gene editing", "biotech")),
}

_SAFE_SHORT_TECH_ALIASES = frozenset(
    {"amd", "tsm", "kla", "euv", "tpu", "aws", "hbm", "n2", "xpu", "smr", "umc", "ald"}
)

_DIRECT_TECH_INDUSTRIES = frozenset(
    {
        # TradingView / FactSet
        "semiconductors",
        "electronic production equipment",
        "computer processing hardware",
        "computer peripherals",
        "computer communications",
        "telecommunications equipment",
        "electronic equipment/instruments",
        "electrical products",
        "biotechnology",
        "aerospace & defense",
        # Yahoo assetProfile enrichment
        "semiconductor equipment & materials",
        "communication equipment",
        "computer hardware",
        "electronic components",
        "software - infrastructure",
        "scientific & technical instruments",
        "diagnostics & research",
        "electrical equipment & parts",
        "solar",
    }
)

_CONDITIONAL_TECH_INDUSTRIES = frozenset(
    {
        # TradingView / FactSet
        "packaged software",
        "internet software/services",
        "data processing services",
        "alternative power generation",
        "electric utilities",
        "industrial machinery",
        "medical specialties",
        "chemicals: specialty",
        "motor vehicles",
        # Yahoo assetProfile enrichment
        "software - application",
        "information technology services",
        "internet content & information",
        "medical devices",
        "medical instruments & supplies",
        "specialty industrial machinery",
        "utilities - independent power producers",
        "utilities - regulated electric",
        "utilities - renewable",
        "auto manufacturers",
        "electronic gaming & multimedia",
        "telecom services",
        "specialty chemicals",
    }
)

_SEMI_HARDWARE_INDUSTRIES = frozenset(
    {
        "semiconductors",
        "semiconductor equipment & materials",
        "electronic components",
        "computer hardware",
        "communication equipment",
        "electronic production equipment",
        "computer processing hardware",
        "computer peripherals",
        "computer communications",
        "telecommunications equipment",
        "electronic equipment/instruments",
    }
)

_DIRECT_TECH_SECTORS = frozenset(
    {
        "technology",
        "electronic technology",
        "technology services",
    }
)

_SEMI_BENCHMARK_KNOWN_TICKERS = frozenset(
    {
        "NVDA", "TSM", "2330.TW", "UMC", "2303.TW", "2454.TW", "3711.TW",
        "6857.T", "8035.T", "6146.T", "6920.T",
        "SKHY", "000660.KS", "005930.KS",
        "ASML", "ASML.AS", "ASM.AS", "BESI.AS", "IFX.DE", "STM", "STMPA.PA", "0981.HK",
        "MU", "AVGO", "AMD", "INTC", "ARM", "ALAB", "CRDO",
        "COHR", "LITE", "AAOI", "FN", "MRVL", "AMAT", "LRCX", "KLAC", "SNPS", "CDNS",
        "TXN", "QCOM", "ADI", "NXPI", "ON", "MCHP", "MPWR", "TER", "ONTO", "CAMT",
        "ACLS", "AMKR", "ASX", "SMCI", "ANET", "CIEN", "CLS", "WDC", "STX", "SNDK",
    }
)

_EXCLUDED_NON_TECH_SECTORS = frozenset(
    {
        "real estate",
        "consumer defensive",
        "financial services",
        "finance",
        "consumer non-durables",
        "retail trade",
        "commercial services",
        "distribution services",
        "consumer services",
        "non-energy minerals",
    }
)

_NON_EQUITY_SYMBOL_RE = re.compile(
    r"(?:[=^]|-(?:USD|EUR|GBP|CAD|AUD|JPY|WT|WS|UN|RT|P[A-Z]?)$|\.(?:WS|WT|RT|U)$)",
    re.IGNORECASE,
)

_CORP_SUFFIX_RE = re.compile(
    r"(?:,?\s+|\s+)(?:"
    r"inc\.?|incorporated|corp\.?|corporation|ltd\.?|limited|plc|n\.?v\.?|s\.?a\.?|s\.?e\.?|a\.?g\.?"
    r"|co\.?|company|holdings?|group|international|enterprises?|industries?"
    r"|class\s+[a-z]|common\s+stock|ordinary\s+shares?|depositary\s+shares?|adr|ads"
    r")\.?$",
    re.IGNORECASE,
)

_AMBIGUOUS_SINGLE_WORD_ALIASES = frozenset(
    {
        "arm", "meta", "core", "box", "block", "now", "bill", "work", "best", "open",
        "next", "first", "one", "two", "sun", "star", "fast", "pure", "real", "true",
        "tech", "data", "bio", "energy", "power", "global", "united", "american",
        "national", "general", "digital", "smart", "cloud", "space", "quantum",
        "micro", "nano", "cyber", "logic", "vision", "pulse", "wave", "peak", "edge",
        "link", "grid", "nova", "apex", "atlas", "titan", "orbit", "forge", "spark",
        "shift", "scale", "applied", "advanced", "universal", "integrated", "silicon",
        "optical", "network", "networks", "systems", "technologies", "technology",
        "semiconductor", "semiconductors", "therapeutics", "biosciences", "sciences",
        "scientific", "electronics", "electric", "computing", "research", "labs",
        "communications", "devices", "materials", "instruments", "photon", "photonics",
        "constellation", "rocket", "bloom", "super", "western", "eastern", "southern",
        "northern", "pacific", "atlantic", "standard", "premier", "prime", "select",
    }
)

_TECH_DEEPTECH_TEXT_RE = re.compile(
    r"\b(?:"
    r"semiconductor|foundry|wafer|lithography|euv|cowos|interposer|hbm\d?|dram|nand|flash"
    r"|gpu|tpu|npu|asic|xpu|fpga|chiplet|silicon\s+photonics|co-?packaged\s+optics|optical\s+transceiver|laser|vcsel|serdes"
    r"|ai\s+(?:chip|chips|server|servers|cluster|datacenter|data\s+center|infrastructure|inference|training|model|accelerator|cloud)"
    r"|data\s*center|hyperscaler|liquid\s+cooling|immersion\s+cooling|fuel\s+cell|sofc|smr|small\s+modular\s+reactor|nuclear\s+(?:power|reactor)|fusion"
    r"|quantum\s+(?:computing|computer|qubit|chip|processor)|humanoid|robotics?|autonomous\s+(?:driving|vehicle)|lidar"
    r"|crispr|gene\s+(?:editing|therapy)|mrna|biotech|fda\s+(?:approv|breakthrough|clearance)|phase\s*[23]\s+trial|clinical\s+trial"
    r"|aerospace|satellite|orbital\s+launch|rocket|spacecraft|hypersonic|defense\s+tech|drone"
    r"|llm|open-?weight|cuda|rocm|triton|compiler|kernel|quantization"
    r")\b",
    re.IGNORECASE,
)

_ARM_SILICON_CTX_RE = re.compile(
    r"(?:(?<![a-z0-9-])arm(?:'s|-based)?\s+(?:cpu|cpus|core|cores|soc|socs|chip|chips|isa|"
    r"architecture|processor|processors|server|servers|silicon|foundry|license|licensing|ipo)\b"
    r"|\b(?:cpu|soc|isa|neoverse|cortex|graviton|grace)\s+arm(?![a-z0-9-]))",
    re.IGNORECASE,
)
_META_COMPANY_CTX_RE = re.compile(
    r"(?<![a-z0-9-])meta(?:'s)?(?![a-z0-9-])(?!\s+(?:learning|analysis|analyses|heuristic|heuristics|"
    r"model|models|surface|surfaces|material|materials|atom|atoms|data|stable|stability|"
    r"bolic|bolism|static|stasis|cognitive|programming|language|study|studies|review|reviews)\b)",
    re.IGNORECASE,
)

# Contextual AMD (Advanced Micro Devices) guard: excludes ophthalmology / macular degeneration
# ("wet AMD", "dry AMD", "age-related macular degeneration (AMD)", retinal/anti-VEGF trials).
_AMD_TOKEN_RE = re.compile(r"(?<![a-z0-9-])amd(?:'s)?(?![a-z0-9-])", re.IGNORECASE)
_AMD_MEDICAL_NOISE_RE = re.compile(
    r"(?:\b(?:wet|dry|neovascular|exudative|non-?exudative|intermediate|early|late|geographic)\s+amd\b"
    r"|\bamd\s+(?:patients?|eyes?|retina|retinal|vision|blindness|lesions?|progression|therapy|treatment|injection|drug|trial)\b"
    r"|\b(?:macular\s+degeneration|retinal\s+pigment|ophthalmolog|intravitreal|anti-?vegf|photoreceptor|drusen|choroidal|fovea|ocular|eye\s+disease)\b)",
    re.IGNORECASE,
)
# Only words the company alone uses can override an eye-disease context: medical papers also mention
# GPUs, training, inference and NVIDIA cards.
_AMD_COMPANY_RE = re.compile(
    r"\b(?:ryzen|epyc|radeon|instinct|rocm|mi\d{3}[a-z]?|threadripper|xilinx|advanced\s+micro\s+devices|lisa\s+su)\b",
    re.IGNORECASE,
)

# Contextual NVIDIA Rubin architecture guard: excludes astronomy / Vera C. Rubin Observatory (LSST).
_RUBIN_TOKEN_RE = re.compile(r"(?<![a-z0-9-])rubin(?:'s)?(?![a-z0-9-])", re.IGNORECASE)
_RUBIN_ASTRO_NOISE_RE = re.compile(
    r"\b(?:vera\s+(?:c\.?\s+)?rubin\s+observatory|rubin\s+observatory|lsst|telescope|astronomy|"
    r"astrophysic\w*|supernova\w*|galax(?:y|ies)|exoplanet\w*|asteroid\w*|cosmos|sky\s+survey|cosmolog\w*)\b",
    re.IGNORECASE,
)
_RUBIN_NVIDIA_CTX_RE = re.compile(
    r"\b(?:nvidia|blackwell|nvlink|cuda|gb200|gb300|vr200|r100|r200|gpu|gpus|accelerator|chip|chips|"
    r"silicon|tsmc|cowos|interposer|hbm\d?|packaging|wafer|rack|server|datacenter|data\s+center|"
    r"inference|training|foundry|tape-?out|yield|architecture|ultra)\b",
    re.IGNORECASE,
)

# Names only NVIDIA's Rubin products use; the observatory also has GPUs, racks and data centers.
_RUBIN_PRODUCT_RE = re.compile(r"\b(?:nvidia|blackwell|nvl\s?\d+|cpx|vr200|rubin\s+ultra)\b", re.IGNORECASE)

# Contextual Cadence Design Systems ($CDNS) guard (Catalyst only; Track 2B has no cashtags):
# - Recognizes unambiguous Cadence EDA products & tickers immediately ("Cadence Virtuoso",
#   "TSMC certifies the Cadence Innovus flow", "$CDNS").
# - Uses an extended ordinary-English + bank denylist to strip rhythm/schedule phrasing
#   ("six-month cadence", "two-year node cadence", "9-month development cadence", "annual chip cadence",
#   "release cadence", "Cadence Bank") without requiring a narrow word-prefix whitelist, so headlines
#   like "Nvidia taps Cadence power analysis tool" and "Cadence CEO Anirudh Devgan Sells 3,779 Shares"
#   match cleanly.
_CADENCE_TOKEN_RE = re.compile(r"(?<![a-z0-9-])cadence(?:['’]s)?(?![a-z0-9-])", re.IGNORECASE)
_CADENCE_PRODUCT_RE = re.compile(
    r"(?<![a-z0-9-])cadence(?:['’]s)?\s+(?:design|cerebrus|palladium|virtuoso|innovus|allegro|spectre|"
    r"tensilica|millennium|protium|xcelium|jasper|voltus|tempus|clarity|celsius|orcad|pegasus|"
    r"\(?(?:nasdaq:\s?)?\$?cdns)\b",
    re.IGNORECASE,
)
_CADENCE_ENGLISH_NOISE_RE = re.compile(
    r"(?:"
    r"\b(?:release|update|shipping|ship|launch|product|deployment|deploy|publishing|publication|"
    r"reporting|review|sprint|meeting|training|sampling|observing|observation|survey|imaging|"
    r"capture|measurement|data|astronomy|astronomical|development|dev|engineering|innovation|"
    r"refresh|upgrade|iteration|build|patch|hardware|software|model|chip|node|process|"
    r"architecture|silicon|gpu|cpu|ai|foundry|production|manufacturing|delivery|rollout|"
    r"faster|rapid|steady|regular|normal|high|low|daily|weekly|monthly|quarterly|annual|"
    r"yearly|biweekly|biannual|semiannual|new|same|higher|lower|slower|quicker|shorter|"
    r"longer|fixed|variable|strict|tight|brisk|aggressive|accelerated|predictable|consistent|"
    r"constant|natural|human|walking|running|cycling|pedal|step|speech|voice|rhythmic|musical|"
    r"its|their|our|your|my|this|that)\s+cadence\b"
    r"|\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|twelve|eighteen|multi|bi|semi)"
    r"[- ]?(?:day|week|month|year)s?\s+(?:[a-z0-9-]+\s+)?cadence\b"
    r"|\b(?:a|an)\s+cadence\b"
    r"|\bcadence\s+(?:of|bank)\b"
    r")",
    re.IGNORECASE,
)
_CADENCE_COMPANY_CTX_RE = re.compile(
    r"\b(?:"
    r"cadence(?:['’]s)?\s+(?:ceo|cfo|cto|stock|shares|earnings|revenue|guidance|forecast|raises|"
    r"cuts|beats|misses|certif\w*|acquir\w*|announc\w*|unveil\w*|launch\w*|partner\w*|introduc\w*|"
    r"releases|reports|adds|expands|completes|appoints|collaborat\w*|power\s+analysis|ai|ip)"
    r"|eda|synopsys|siemens\s+eda|ansys|cdns|nvidia|tsmc|intel|foundry|semiconductor|silicon|"
    r"chip(?:let|s|\s*-?design)?|wafer|asic|soc|rtl|tape-?out|verification|emulation|power\s+analysis|"
    r"3d-?ic|1\.6nm|2nm|18a|14a|a16|earnings|shares"
    r")\b",
    re.IGNORECASE,
)

# Company names that are also ordinary words: `5 micron pitch`, `threat intel`,
# an NVIDIA `Tesla T4`/`V100` card or a `3 tesla` magnet, `Blackwell dominance` in statistics.
_AMBIGUOUS_NAME_RES: dict[str, re.Pattern[str]] = {
    "micron": re.compile(
        r"(?<![a-z0-9-])(?<!\d )(?<!sub )(?<!per )(?<!one )(?<!few )(?<!half )(?<!square )(?<!cubic )micron(?![a-z0-9-])"
    ),
    "intel": re.compile(
        r"(?<![a-z0-9-])(?<!threat )(?<!market )(?<!competitive )(?<!security )(?<!cyber )(?<!source )intel(?![a-z0-9-])"
    ),
    "tesla": re.compile(
        r"(?<![a-z0-9-])(?<!\d )(?<!nvidia )tesla(?![a-z0-9-])(?!\s+(?:t4|k\d{2}|p(?:4|40|100)|v100|m\d{2}|mri|scanner|magnet)\b)"
    ),
    "blackwell": re.compile(
        r"(?<![a-z0-9-])blackwell(?![a-z0-9-])(?!\s+(?:dominan|order|experiment|sufficien|theorem|optimal|approachab))"
    ),
}


def _is_cadence_company_mention(low_text: str) -> bool:
    """Return True when `cadence` refers to Cadence Design Systems ($CDNS) rather than ordinary English cadence."""
    if not low_text or not _CADENCE_TOKEN_RE.search(low_text):
        return False
    if _CADENCE_PRODUCT_RE.search(low_text):
        return True
    cleaned = _CADENCE_ENGLISH_NOISE_RE.sub(" ", low_text)
    if not _CADENCE_TOKEN_RE.search(cleaned):
        return False
    return bool(_CADENCE_COMPANY_CTX_RE.search(low_text))


def _mentions_name(name: str, low_text: str) -> bool:
    """Return True when `name` occurs as a whole word and, for ambiguous names, means the company."""
    if name == "cadence":
        return _is_cadence_company_mention(low_text)
    pattern = _AMBIGUOUS_NAME_RES.get(name) or re.compile(rf"(?<![a-z0-9-]){re.escape(name)}(?![a-z0-9-])")
    return bool(pattern.search(low_text))


def _is_amd_company_mention(low_text: str) -> bool:
    """Return True when `amd` refers to AMD the semiconductor company rather than macular degeneration."""
    if not low_text or not _AMD_TOKEN_RE.search(low_text):
        return False
    if _AMD_MEDICAL_NOISE_RE.search(low_text) and not _AMD_COMPANY_RE.search(low_text):
        return False
    return True


def _is_nvidia_rubin_mention(low_text: str) -> bool:
    """Return True when `rubin` refers to NVIDIA's Rubin silicon architecture rather than Rubin Observatory."""
    if not low_text or not _RUBIN_TOKEN_RE.search(low_text):
        return False
    if _RUBIN_PRODUCT_RE.search(low_text):
        return True
    return not _RUBIN_ASTRO_NOISE_RE.search(low_text) and bool(_RUBIN_NVIDIA_CTX_RE.search(low_text))


_POLY_STOPWORDS = frozenset(
    {
        "will", "what", "when", "where", "which", "before", "after", "above", "below",
        "reach", "release", "launch", "announce", "first", "next", "best", "most",
        "market", "price", "stock", "stocks", "share", "shares", "year", "month", "week", "quarter",
        "2025", "2026", "2027", "2028", "january", "february", "march", "april",
        "june", "july", "august", "september", "october", "november", "december",
        "yes", "no", "true", "false", "over", "under", "more", "than", "from", "with",
        "have", "does", "into", "this", "that", "their", "company", "model",
        "today", "surge", "surges", "surging", "jump", "jumps", "drop", "drops", "fall", "falls",
        "rise", "rises", "rally", "rallies", "plunge", "plunges", "soar", "soars",
        "why", "here", "could", "should", "would", "about", "says", "said",
        "report", "reports", "earnings", "wall", "street", "analyst", "analysts", "rating",
        "target", "buy", "sell", "hold", "upgrade", "downgrade", "nasdaq", "nyse",
    }
)


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return float(ordered[mid])
    return 0.5 * (float(ordered[mid - 1]) + float(ordered[mid]))


def _make_catalyst_id(platform: str, key: str) -> str:
    return hashlib.sha1(f"{platform}:{key}".encode("utf-8")).hexdigest()[:16]


def _format_market_cap(mcap: float | None) -> str:
    if mcap is None or mcap <= 0:
        return ""
    if mcap >= 1e12:
        return f"${mcap / 1e12:.2f}T"
    if mcap >= 1e9:
        return f"${mcap / 1e9:.1f}B"
    if mcap >= 1e6:
        return f"${mcap / 1e6:.0f}M"
    return f"${mcap:,.0f}"


def _is_candidate_equity_symbol(raw_sym: str | None) -> str | None:
    """Validate and filter candidate equity symbols (blocking indices, crypto, FX, and warrants)."""
    raw = str(raw_sym or "").strip().upper()
    if not raw or _NON_EQUITY_SYMBOL_RE.search(raw):
        return None
    return validate_ticker_symbol(raw)


def _derive_dynamic_company_aliases(
    sym: str,
    company_name: str,
    industry: str = "",
    news_titles: list[str] | None = None,
) -> tuple[str, list[str], list[str]]:
    """Dynamically build `(display_name, entity_aliases, domain_keywords)` for ANY public company."""
    profile = TICKER_ENTITY_PROFILES.get(sym)
    clean_name = " ".join((company_name or "").split()).strip()
    if not clean_name and profile is not None:
        clean_name = profile[0]
    if not clean_name:
        clean_name = sym

    aliases: list[str] = []
    seen_alias: set[str] = set()

    def _add_alias(candidate: str) -> bool:
        a = " ".join(candidate.lower().split()).strip(" ,.-")
        if not a or a in seen_alias:
            return False
        words = a.split()
        if len(words) == 1:
            if len(a) < 4 or a in _AMBIGUOUS_SINGLE_WORD_ALIASES:
                return False
        seen_alias.add(a)
        aliases.append(a)
        return True

    base = clean_name
    for _ in range(3):
        stripped = _CORP_SUFFIX_RE.sub("", base).strip(" ,.-")
        if not stripped or stripped == base:
            break
        base = stripped

    base_accepted = False
    if base and base.lower() != sym.lower():
        base_accepted = _add_alias(base)
        parts = base.split()
        if len(parts) >= 2 and parts[-1].lower() in _AMBIGUOUS_SINGLE_WORD_ALIASES:
            _add_alias(" ".join(parts[:-1]))

    if base_accepted and clean_name.lower() != base.lower() and clean_name.lower() != sym.lower():
        _add_alias(clean_name)

    domain_kws: list[str] = []
    seen_kw: set[str] = set()

    def _add_kw(kw: str) -> None:
        k = " ".join(kw.lower().split()).strip(" ,.-")
        if not k or len(k) < 2 or k in seen_kw or k in _POLY_STOPWORDS:
            return
        seen_kw.add(k)
        domain_kws.append(k)

    if profile is not None:
        for pa in profile[1]:
            if pa.lower() not in seen_alias:
                seen_alias.add(pa.lower())
                aliases.append(pa.lower())
        for pk in profile[2]:
            _add_kw(pk)

    if industry:
        for chunk in re.split(r"[/,&-]+", industry):
            c = chunk.strip().lower()
            if len(c) >= 3 and c not in _POLY_STOPWORDS:
                _add_kw(c)

    if news_titles:
        joined_news = " ".join(news_titles[:4]).lower()
        for m in _TECH_DEEPTECH_TEXT_RE.findall(joined_news):
            _add_kw(m)
        for tok in re.findall(r"[a-z0-9][a-z0-9.-]{2,}", joined_news):
            t = tok.strip(".-")
            if len(t) >= 4 and t not in _POLY_STOPWORDS and not t.isdigit() and t not in seen_alias:
                _add_kw(t)
            if len(domain_kws) >= 10:
                break

    return clean_name, aliases[:10], domain_kws[:10]


def _screener_tech_tier(
    sym: str,
    company_name: str,
    sector: str,
    industry: str,
    sources: set[str] | None = None,
) -> int:
    """Classify a discovery candidate into priority tiers before spending headline-enrichment calls."""
    if sym in TICKER_ENTITY_PROFILES or sym in _SEMI_BENCHMARK_KNOWN_TICKERS:
        return 2

    ind_low = (industry or "").strip().lower()
    sec_low = (sector or "").strip().lower()
    text = f"{company_name} {industry}"

    if ind_low in _DIRECT_TECH_INDUSTRIES or sec_low in _DIRECT_TECH_SECTORS:
        return 2
    if _TECH_DEEPTECH_TEXT_RE.search(text):
        return 2
    if ind_low in _CONDITIONAL_TECH_INDUSTRIES:
        return 1
    if not ind_low and not sec_low:
        return 1
    return 0


def _is_tech_or_deeptech_equity(
    sym: str,
    company_name: str,
    sector: str,
    industry: str,
    news_titles: list[str],
) -> bool:
    """Determine dynamically whether a market-wide equity mover belongs to our tech/deep-tech radar."""
    if sym in TICKER_ENTITY_PROFILES or sym in _SEMI_BENCHMARK_KNOWN_TICKERS:
        return True

    ind_low = (industry or "").strip().lower()
    sec_low = (sector or "").strip().lower()
    combined_text = f"{company_name} {industry} {' '.join(news_titles[:5])}"

    if ind_low in _DIRECT_TECH_INDUSTRIES:
        return True

    if ind_low in _CONDITIONAL_TECH_INDUSTRIES:
        if _TECH_DEEPTECH_TEXT_RE.search(combined_text):
            return True
        if sec_low in _DIRECT_TECH_SECTORS:
            return True
        return False

    if sec_low in _DIRECT_TECH_SECTORS:
        return True

    if sec_low in _EXCLUDED_NON_TECH_SECTORS:
        return False

    return bool(_TECH_DEEPTECH_TEXT_RE.search(combined_text))
