"""
Shared voice/visual-style/character defaults used by both frontends
(app.py's Streamlit UI and server.py's HTML UI), so the two stay in sync
instead of duplicating this prompt text.
"""

DEFAULT_VOICE_PROFILE = (
    "Cheerful, warm, high-energy voice singing a children's nursery rhyme. "
    "Bright and sing-song, like a friendly kindergarten teacher. "
    "Clear, simple pronunciation a toddler can follow, lively upbeat pace. "
    "Melodic and playful with a big smile in the voice. "
    "Bouncy rhythm that lands on the beat of a happy nursery-rhyme tune."
)

DEFAULT_VOICE_PROFILE_STORY = (
    "Warm, calm, gentle voice telling a bedtime story -- spoken, not sung. "
    "Like a kind parent or teacher reading aloud, unhurried and soothing "
    "pace with soft expressive warmth. Clear, simple pronunciation a "
    "toddler can follow. Gentle emphasis on key story moments, no rhyme "
    "or musical rhythm."
)

DEFAULT_VOICE_PROFILE_GAME = (
    "Playful, curious game-show-host voice, spoken not sung. Asks the "
    "question with rising, inviting excitement like it's a fun puzzle, a "
    "brief suspenseful pause, then a big warm celebratory reveal line "
    "('There it is!'). Clear, simple pronunciation a toddler can follow, "
    "full of encouraging energy."
)

BASE_STYLE_PREFIX = (
    "Cute 3D-animated cartoon in the style of a children's nursery-rhyme show. "
    "Bright saturated candy colors, soft rounded shapes, big friendly eyes, "
    "glossy Pixar-like rendering, cheerful sunny lighting, simple playful "
    "backgrounds. Wholesome and toddler-friendly. "
)

DEFAULT_STYLE_PREFIX_ANIMAL = BASE_STYLE_PREFIX + (
    "Non-human animal characters only (e.g. bunnies, puppies, kittens) with "
    "clearly non-human, non-photorealistic cartoon faces — no human "
    "characters, no human faces, no people."
)

DEFAULT_STYLE_PREFIX_HUMAN = BASE_STYLE_PREFIX + (
    "Stylized cartoon human characters only, depicted as middle-aged adults "
    "(roughly 30s-40s in appearance, not elderly, not young adult) with clearly "
    "adult body proportions and faces (no children, no babies, no toddlers, no "
    "minors of any age). Simple, friendly, non-photorealistic cartoon "
    "rendering — avoid photorealistic or lifelike faces, which are more "
    "likely to be blocked by video-generation safety filters."
)

CHARACTER_CONSTRAINT_ANIMAL = (
    "friendly animal characters (no human children or people)"
)
CHARACTER_CONSTRAINT_HUMAN = (
    "friendly stylized cartoon human characters depicted as middle-aged "
    "adults (roughly 30s-40s, not elderly, not young adult) only — never "
    "children, babies, toddlers, or minors of any age — with simple "
    "non-photorealistic faces"
)
