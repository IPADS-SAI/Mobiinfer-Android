package com.mobiinfer.demo

import android.os.Bundle
import android.view.View
import android.widget.MediaController
import android.widget.TextView
import android.widget.VideoView
import androidx.appcompat.app.AppCompatActivity
import java.io.File

/** Full-screen looping playback of a generated clip. */
class VideoPlayerActivity : AppCompatActivity() {

    companion object {
        const val EXTRA_PATH = "extra_video_path"

        fun show(activity: AppCompatActivity, path: String) {
            activity.startActivity(
                android.content.Intent(activity, VideoPlayerActivity::class.java)
                    .putExtra(EXTRA_PATH, path)
            )
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_video_player)
        val videoView = findViewById<VideoView>(R.id.video_player_view)
        val tvMissing = findViewById<TextView>(R.id.tv_video_player_missing)
        val path = intent.getStringExtra(EXTRA_PATH)
        if (path.isNullOrBlank() || !File(path).exists()) {
            tvMissing.visibility = View.VISIBLE
            return
        }
        val controller = MediaController(this)
        controller.setAnchorView(videoView)
        videoView.setMediaController(controller)
        videoView.setVideoPath(path)
        videoView.setOnPreparedListener { mp ->
            mp.isLooping = true
            videoView.start()
        }
        findViewById<View>(R.id.video_player_root).setOnClickListener { finish() }
    }
}