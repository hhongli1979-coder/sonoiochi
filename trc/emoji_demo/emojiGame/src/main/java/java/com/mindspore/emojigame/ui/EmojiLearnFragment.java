package java.com.mindspore.emojigame.ui;

import android.os.Bundle;
import android.view.LayoutInflater;
import android.view.View;
import android.view.ViewGroup;

import androidx.activity.OnBackPressedCallback;
import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.fragment.app.Fragment;
import androidx.navigation.fragment.NavHostFragment;

import java.com.mindspore.Constants;
import java.com.mindspore.emojigame.R;
import java.com.mindspore.emojigame.data.CachedData;
import java.com.mindspore.emojigame.databinding.FragmentLearnEmojiBinding;
import java.com.mindspore.emojigame.images.ImageHelper;
import java.com.mindspore.emojigame.images.ImageHelperImpl;
import java.util.LinkedList;

public class EmojiLearnFragment extends Fragment implements View.OnClickListener {

    public static final String EMOJI_LIST_ARG = "emoji_list";

    private FragmentLearnEmojiBinding mViewBinding;

    private final LinkedList<Integer> mQueueEmoji = new LinkedList<>();
    private int mCurrentEmojiLabel = 0;

    private ImageHelper mImageHelper;

    @Override
    public void onCreate(@Nullable Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        CachedData.getInstance().clearTrainingMap();

        for (int i = 0; i < 3; i++) {
            mQueueEmoji.addAll(getArguments().getIntegerArrayList(EMOJI_LIST_ARG));
        }
    }

    @Nullable
    @Override
    public View onCreateView(@NonNull LayoutInflater inflater, @Nullable ViewGroup container, @Nullable Bundle savedInstanceState) {
        mViewBinding = FragmentLearnEmojiBinding.inflate(inflater);
        return mViewBinding.getRoot();
    }

    @Override
    public void onViewCreated(@NonNull View view, @Nullable Bundle savedInstanceState) {
        super.onViewCreated(view, savedInstanceState);

        mImageHelper = new ImageHelperImpl(requireContext());

        mViewBinding.nextButton.setOnClickListener(this);

        updateEmoji(mQueueEmoji.pop());

        disableBackNavigation();
    }

    @Override
    public void onClick(View v) {
        if (v.getId() == R.id.nextButton) {
            onNextClicked();
        }
    }

    private void onNextClicked() {
        CachedData.getInstance().addNewTrainingFile(mImageHelper.saveBitmapAsJpeg(mViewBinding.drawView.getCroppedBitmap()), mCurrentEmojiLabel);

        if (mQueueEmoji.isEmpty()) {
            NavHostFragment.findNavController(this).navigate(R.id.action_emoji_learn_to_learning_process);
            return;
        }

        mViewBinding.drawView.resetAndInvalidate();
        updateEmoji(mQueueEmoji.pop());

    }

    private void updateEmoji(int label) {
        mCurrentEmojiLabel = label;
        mViewBinding.emojiView.setImageResource(Constants.emojiMap.get(label));
        updateCounter();
    }

    private void updateCounter() {
        mViewBinding.counterView.setText(String.format("%d/%d", CachedData.getInstance().getEmojiQuantity()*3 - mQueueEmoji.size(), CachedData.getInstance().getEmojiQuantity()*3));
    }

    private void disableBackNavigation() {
        requireActivity().getOnBackPressedDispatcher().addCallback(getViewLifecycleOwner(), new OnBackPressedCallback(true) {
            @Override
            public void handleOnBackPressed() { }
        });
    }

}
