package java.com.mindspore.emojigame.ui;

import android.graphics.Bitmap;
import android.os.Bundle;
import android.view.LayoutInflater;
import android.view.View;
import android.view.ViewGroup;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.fragment.app.Fragment;
import androidx.navigation.fragment.NavHostFragment;

import java.com.mindspore.MindSporeApi;
import java.com.mindspore.emojigame.R;
import java.com.mindspore.emojigame.databinding.FragmentEmojiTestBinding;
import java.com.mindspore.emojigame.images.ImageHelper;
import java.com.mindspore.emojigame.images.ImageHelperImpl;
import java.io.File;
import java.util.ArrayList;
import java.util.List;

public class EmojiRecognizeFragment extends Fragment implements DrawView.OnDrawListener, View.OnClickListener {

    private static final List<Integer> mSmiles = new ArrayList<>();

    static {
        mSmiles.add(R.drawable.ic_smile_face);
        mSmiles.add(R.drawable.ic_smile_heart_eyes);
        mSmiles.add(R.drawable.ic_smile_tongue);
    }

    private FragmentEmojiTestBinding mViewBinding;

    private ImageHelper mImageHelper;

    @Nullable
    @Override
    public View onCreateView(@NonNull LayoutInflater inflater, @Nullable ViewGroup container, @Nullable Bundle savedInstanceState) {
        mViewBinding = FragmentEmojiTestBinding.inflate(inflater);
        return mViewBinding.getRoot();
    }

    @Override
    public void onViewCreated(@NonNull View view, @Nullable Bundle savedInstanceState) {
        super.onViewCreated(view, savedInstanceState);

        mImageHelper = new ImageHelperImpl(requireContext());

        mViewBinding.drawView.setDrawListener(this);
        mViewBinding.backButton.setOnClickListener(this);
        mViewBinding.nextButton.setOnClickListener(this);
        mViewBinding.startButton.setOnClickListener(this);
    }

    @Override
    public void onDrawComplete(Bitmap bitmap) {
        mViewBinding.emojiView.setImageBitmap(null);
        mViewBinding.startButton.setVisibility(View.VISIBLE);
    }

    @Override
    public void onClick(View v) {
        if (v.getId() == R.id.backButton) {
            NavHostFragment.findNavController(this).navigateUp();
        } else if (v.getId() == R.id.nextButton) {
            mViewBinding.drawView.resetAndInvalidate();
            mViewBinding.emojiView.setImageBitmap(null);
            mViewBinding.startButton.setVisibility(View.VISIBLE);
        } else if (v.getId() == R.id.startButton) {
            if (!mViewBinding.drawView.isEmpty()) {
                performRecognizing();
            }
        }
    }

    private void performRecognizing() {
        File savedImage = mImageHelper.saveBitmapAsJpeg(mViewBinding.drawView.getCroppedBitmap());

        mViewBinding.drawView.reset();

        int result = MindSporeApi.recognizeEmoji(savedImage.getPath());

        if (result > 0)
            mViewBinding.emojiView.setImageResource(result);

        mViewBinding.startButton.setVisibility(View.INVISIBLE);

        mImageHelper.deleteFile(savedImage);
    }

}
