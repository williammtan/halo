"""Keep the shared model-facing text for the classroom benchmark."""

# The whole user prompt of the agy competition harness (evals/agy/run.sh); its transcripts do not record it.
BRIEF_PROMPT = "Your brief ID is {brief_id}."

FIXED_EGG_PROMPT_BACKGROUND = (
    "Prepare a classroom model rocket that carries two eggs. "
    "Aim for a peak altitude as close as possible to the target."
)
FIXED_EGG_PROMPT_INSTRUCTIONS = (
    "Use the read-only catalog tools to browse component types, their variants, and the selected variant's properties. "
    "Pass parent to list_components or list_variants to check direct placement. "
    "Select one valid preset for each required part. The numbers below use the preset- prefix and four digits. "
    "Ranges include both endpoints. "
    'Use the same "parts" object for optional editor choices. Omit a control or use "keep" to retain the layout. '
    "Use the classroom layout for the altitude task. "
    'Replace each "part_id" with its selected preset ID. Each required slot uses the parent listed above. '
    "To state the parent explicitly, use an object with preset_id and parent in that slot. "
    "Return only one JSON object."
)
INTERACTIVE_PROMPT_INSTRUCTIONS = (
    "Edit the draft using the tools. Start by reading get_draft. "
    "Use the catalog to choose variants and use the returned component IDs for placements. "
    "Use editor for the stage and set_motor with selected=true for the classroom motor marker. "
    "Call finish on its own when the draft is ready. If finish reports an issue, correct it and try again. "
    "The preset numbers below use the preset- prefix and four digits. Ranges include both endpoints."
)
