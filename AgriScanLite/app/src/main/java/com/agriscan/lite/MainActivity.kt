package com.agriscan.lite

import android.app.Activity
import android.content.Intent
import android.graphics.Bitmap
import android.net.Uri
import android.os.Bundle
import android.provider.MediaStore
import android.view.View
import android.widget.*
import androidx.appcompat.app.AppCompatActivity
import androidx.activity.result.contract.ActivityResultContracts

/**
 * AgriScan Lite - on-device plant disease detection.
 * The TFLite model is bundled in the app and runs entirely on the phone:
 * no server, no MongoDB, no login, no internet.
 */
class MainActivity : AppCompatActivity() {

    private lateinit var classifier: PlantClassifier
    private lateinit var imageView: ImageView
    private lateinit var resultCard: LinearLayout
    private lateinit var plantText: TextView
    private lateinit var diseaseText: TextView
    private lateinit var confidenceText: TextView
    private lateinit var symptomsText: TextView
    private lateinit var chemicalText: TextView
    private lateinit var organicText: TextView
    private lateinit var preventionText: TextView
    private lateinit var actionText: TextView
    private lateinit var hintText: TextView

    private val pickImage = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult()
    ) { result ->
        if (result.resultCode == Activity.RESULT_OK) {
            result.data?.data?.let { uri -> handleImage(uri) }
        }
    }

    private val takePhoto = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult()
    ) { result ->
        if (result.resultCode == Activity.RESULT_OK) {
            (result.data?.extras?.get("data") as? Bitmap)?.let { runPrediction(it) }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        imageView = findViewById(R.id.imageView)
        resultCard = findViewById(R.id.resultCard)
        plantText = findViewById(R.id.plantText)
        diseaseText = findViewById(R.id.diseaseText)
        confidenceText = findViewById(R.id.confidenceText)
        symptomsText = findViewById(R.id.symptomsText)
        chemicalText = findViewById(R.id.chemicalText)
        organicText = findViewById(R.id.organicText)
        preventionText = findViewById(R.id.preventionText)
        actionText = findViewById(R.id.actionText)
        hintText = findViewById(R.id.hintText)

        classifier = PlantClassifier(this)

        findViewById<Button>(R.id.galleryBtn).setOnClickListener {
            pickImage.launch(Intent(Intent.ACTION_PICK, MediaStore.Images.Media.EXTERNAL_CONTENT_URI))
        }
        findViewById<Button>(R.id.cameraBtn).setOnClickListener {
            val intent = Intent(MediaStore.ACTION_IMAGE_CAPTURE)
            if (intent.resolveActivity(packageManager) != null) takePhoto.launch(intent)
            else Toast.makeText(this, "No camera available", Toast.LENGTH_SHORT).show()
        }
    }

    private fun handleImage(uri: Uri) {
        @Suppress("DEPRECATION")
        val bmp = MediaStore.Images.Media.getBitmap(contentResolver, uri)
        runPrediction(bmp)
    }

    private fun runPrediction(bmp: Bitmap) {
        imageView.setImageBitmap(bmp)
        val result = classifier.classify(bmp)

        if (result.confidence < 40f) {   // confidence threshold (same safety idea as web app)
            resultCard.visibility = View.GONE
            hintText.visibility = View.VISIBLE
            hintText.text = "Low confidence (${result.confidence.toInt()}%).\n" +
                "Top guesses: ${result.top3}\n\nTry a clearer, closer photo of a single leaf."
            return
        }

        hintText.visibility = View.GONE
        resultCard.visibility = View.VISIBLE
        val t = Treatments.forClass(result.label)
        plantText.text = t.plant
        diseaseText.text = t.disease
        confidenceText.text = "Confidence: ${"%.1f".format(result.confidence)}%"
        symptomsText.text = "Symptoms: ${t.symptoms}"
        chemicalText.text = "Chemical: ${t.chemical}"
        organicText.text = "Organic: ${t.organic}"
        preventionText.text = "Prevention:\n${t.prevention}"
        actionText.text = t.action
    }

    override fun onDestroy() {
        classifier.close()
        super.onDestroy()
    }
}
