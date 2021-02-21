package java.com.mindspore.emojigame.ui;

import android.graphics.Bitmap;
import android.graphics.Typeface;
import android.os.Bundle;
import android.text.Spannable;
import android.text.SpannableString;
import android.text.style.StyleSpan;
import android.view.LayoutInflater;
import android.view.View;
import android.view.ViewGroup;

import androidx.activity.OnBackPressedCallback;
import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.fragment.app.Fragment;
import androidx.navigation.fragment.NavHostFragment;

import java.com.mindspore.MindSporeApi;
import java.com.mindspore.emojigame.R;
import java.com.mindspore.emojigame.databinding.FragmentCharacterTestBinding;
import java.com.mindspore.emojigame.images.ImageHelper;
import java.com.mindspore.emojigame.images.ImageHelperImpl;
import java.io.File;
import java.util.ArrayList;
import java.util.List;

public class LettersRecognizeFragment extends Fragment implements DrawView.OnDrawListener, View.OnClickListener {

    private FragmentCharacterTestBinding mViewBinding;

    private ImageHelper mImageHelper;

    @Nullable
    @Override
    public View onCreateView(@NonNull LayoutInflater inflater, @Nullable ViewGroup container, @Nullable Bundle savedInstanceState) {
        mViewBinding = FragmentCharacterTestBinding.inflate(inflater);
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
        mViewBinding.resultTextView.setText("");
        mViewBinding.startButton.setVisibility(View.VISIBLE);
    }

    @Override
    public void onClick(View v) {
        if (v.getId() == R.id.backButton) {
            NavHostFragment.findNavController(this).navigateUp();
        } else if (v.getId() == R.id.nextButton) {
            mViewBinding.drawView.resetAndInvalidate();
            mViewBinding.resultTextView.setText("");
        } else if (v.getId() == R.id.startButton) {
            if (!mViewBinding.drawView.isEmpty()) {
                performRecognizing();
            }
        }
    }

    private void performRecognizing() {
        File savedImage = mImageHelper.saveBitmapAsJpeg(mViewBinding.drawView.getCroppedBitmap());

        mViewBinding.drawView.reset();

        String result = MindSporeApi.recognizeLetter(savedImage.getPath(), getContext());

        SpannableString formattedResult = new SpannableString(getString(R.string.emoji_game_character_result, result));
        formattedResult.setSpan(new StyleSpan(Typeface.BOLD), 11, 11+result.length(), Spannable.SPAN_EXCLUSIVE_EXCLUSIVE);

        mViewBinding.resultTextView.setText(formattedResult);

        mViewBinding.startButton.setVisibility(View.INVISIBLE);

        mImageHelper.deleteFile(savedImage);
    }

}
