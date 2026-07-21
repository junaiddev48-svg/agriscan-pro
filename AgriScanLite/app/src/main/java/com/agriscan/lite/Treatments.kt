package com.agriscan.lite

data class Treatment(
    val plant: String, val disease: String, val symptoms: String,
    val chemical: String, val organic: String, val prevention: String, val action: String
)

/**
 * Same treatment data as your web app, with FIXED matching so dataset names
 * like "Corn_(maize)___Common_rust_" map correctly.
 */
object Treatments {

    private val data = mapOf(
        "apple___apple_scab" to Treatment("Apple", "Apple Scab",
            "Olive-green to black velvety spots on leaves and fruit.",
            "Apply Captan 50 WP (2g/L) OR Myclobutanil (1.5ml/L) every 7-10 days.",
            "Spray sulfur solution (30g/L) weekly. Apply neem oil (5ml/L).",
            "- Plant resistant varieties\n- Prune for air circulation\n- Rake fallen leaves",
            "URGENT: Apply fungicide immediately. Remove infected leaves."),
        "apple___healthy" to Treatment("Apple", "Healthy Apple Tree",
            "No visible symptoms. Healthy green leaves.",
            "No treatment needed.", "Maintain good orchard hygiene.",
            "- Monitor weekly\n- Balanced fertilizer\n- Proper pruning",
            "Continue regular care."),
        "corn___common_rust" to Treatment("Corn/Maize", "Common Rust",
            "Small oval brown pustules on both leaf surfaces.",
            "Apply Azoxystrobin (1ml/L) OR Propiconazole (1ml/L).",
            "Neem oil (5ml/L) + baking soda (10g/L) weekly.",
            "- Plant resistant hybrids\n- Early planting\n- Balanced nitrogen",
            "Apply fungicide within 5 days of first symptoms."),
        "corn___healthy" to Treatment("Corn/Maize", "Healthy Corn Plant",
            "Green healthy leaves, strong stalks.",
            "No treatment needed.", "Continue good practices.",
            "- Regular field scouting\n- Balanced NPK fertilization",
            "Continue regular care."),
        "potato___late_blight" to Treatment("Potato", "Late Blight",
            "Dark brown/black lesions with white fuzzy growth.",
            "Apply Mancozeb (2g/L) + Cymoxanil (0.5g/L) immediately!",
            "Apply copper hydroxide (2g/L) urgently. Remove infected plants.",
            "- Use certified seed potatoes\n- Plant resistant varieties",
            "EXTREME URGENCY! Spray immediately!"),
        "potato___early_blight" to Treatment("Potato", "Early Blight",
            "Dark concentric-ring spots on older leaves.",
            "Apply Chlorothalonil (2g/L) OR Mancozeb (2g/L) every 7-10 days.",
            "Neem oil (5ml/L) weekly. Remove affected leaves.",
            "- Crop rotation\n- Avoid overhead watering",
            "Apply fungicide promptly."),
        "potato___healthy" to Treatment("Potato", "Healthy Potato Plant",
            "Green healthy leaves, vigorous growth.",
            "No treatment needed.", "Continue good agricultural practices.",
            "- Use certified seed potatoes\n- Crop rotation",
            "Continue regular care."),
        "grape___black_rot" to Treatment("Grape", "Black Rot",
            "Brown circular spots on leaves. Black shriveled grapes.",
            "Apply Myclobutanil (1.5ml/L) OR Captan (2g/L).",
            "Spray sulfur (30g/L) weekly. Remove mummified grapes.",
            "- Prune for air circulation\n- Remove mummified grapes",
            "Remove infected grapes immediately."),
        "tomato___bacterial_spot" to Treatment("Tomato", "Bacterial Spot",
            "Small dark spots with yellow halos on leaves.",
            "Apply Copper hydroxide (2g/L) + Mancozeb (2g/L) weekly.",
            "Apply copper soap (1.5g/L). Remove infected plants.",
            "- Use disease-free seeds\n- Avoid overhead watering",
            "Apply copper spray immediately."),
        "tomato___early_blight" to Treatment("Tomato", "Early Blight",
            "Concentric brown rings on lower leaves.",
            "Apply Chlorothalonil (2g/L) OR Mancozeb (2g/L).",
            "Neem oil (5ml/L) weekly. Remove lower infected leaves.",
            "- Mulch around plants\n- Crop rotation",
            "Apply fungicide and remove affected leaves."),
        "tomato___late_blight" to Treatment("Tomato", "Late Blight",
            "Large dark water-soaked blotches; white mold underside.",
            "Apply Mancozeb + Cymoxanil immediately.",
            "Copper hydroxide (2g/L). Remove infected plants.",
            "- Resistant varieties\n- Good airflow",
            "URGENT: spray immediately, can destroy crop fast."),
        "strawberry___leaf_scorch" to Treatment("Strawberry", "Leaf Scorch",
            "Purple to brown spots between leaf veins.",
            "Apply Captan (2g/L) OR Myclobutanil (1.5ml/L).",
            "Spray compost tea weekly. Apply neem oil (5ml/L).",
            "- Plant resistant varieties\n- Remove old leaves",
            "Apply fungicide immediately.")
    )

    private fun normalize(name: String): String {
        var n = name.replace(Regex("\\(.*?\\)"), "")   // drop (maize), (bell)
        n = n.replace(Regex("[,\\s]+"), "_")
        n = n.replace(Regex("_{4,}"), "___")
        return n.trim('_').lowercase()
    }

    fun forClass(className: String): Treatment {
        val norm = normalize(className)
        data[norm]?.let { return it }
        for ((k, v) in data) if (norm.contains(k) || k.contains(norm)) return v

        val plant = className.substringBefore("___")
            .replace(Regex("\\(.*?\\)"), "").replace("_", " ").trim()
        return Treatment(plant,
            className.replace("___", " - ").replace("_", " "),
            "Visible disease symptoms on leaves or fruit.",
            "Consult local agricultural extension service.",
            "Remove infected plant parts. Maintain good garden hygiene.",
            "- Crop rotation (3-4 years)\n- Use disease-free seeds/plants",
            "Monitor closely. Apply appropriate local treatment.")
    }
}
