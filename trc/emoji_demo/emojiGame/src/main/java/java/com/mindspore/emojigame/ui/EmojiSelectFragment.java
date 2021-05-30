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
import androidx.recyclerview.widget.GridLayoutManager;

import java.com.mindspore.emojigame.R;
import java.com.mindspore.emojigame.data.CachedData;
import java.com.mindspore.emojigame.databinding.FragmentEmojiSelectBinding;
import java.com.mindspore.emojigame.emoji.EmojiGridAdapter;
import java.com.mindspore.emojigame.emoji.GridSpacingItemDecoration;

public class EmojiSelectFragment extends Fragment implements View.OnClickListener {

    private static final int GRID_SPAN_COUNT = 3;
    private static final int GRID_SPACING = 30;

    private FragmentEmojiSelectBinding mViewBinding;

    private EmojiGridAdapter mEmojiAdapter = new EmojiGridAdapter();

    @Nullable
    @Override
    public View onCreateView(@NonNull LayoutInflater inflater, @Nullable ViewGroup container, @Nullable Bundle savedInstanceState) {
        mViewBinding = FragmentEmojiSelectBinding.inflate(inflater);
        return mViewBinding.getRoot();
    }

    @Override
    public void onViewCreated(@NonNull View view, @Nullable Bundle savedInstanceState) {
        super.onViewCreated(view, savedInstanceState);

        mViewBinding.nextButton.setOnClickListener(this);

        mViewBinding.emojiView.post(() -> {
            mViewBinding.emojiView.setLayoutManager(new GridLayoutManager(requireContext(), GRID_SPAN_COUNT));
            mViewBinding.emojiView.addItemDecoration(new GridSpacingItemDecoration(GRID_SPAN_COUNT, GRID_SPACING, true));
            mViewBinding.emojiView.setAdapter(mEmojiAdapter);
        });

        mViewBinding.titleView.setText(getString(R.string.emoji_game_select_emoji_title, CachedData.getInstance().getEmojiQuantity()));

        disableBackNavigation();
    }

    @Override
    public void onClick(View v) {
        if (v.getId() == R.id.nextButton) {
            navigateToEmojiLearn();
        }
    }

    private void navigateToEmojiLearn() {
        if (mEmojiAdapter.getSetSelectedLabels().size() != CachedData.getInstance().getEmojiQuantity())
            return;

        Bundle arguments = new Bundle();
        arguments.putIntegerArrayList(EmojiLearnFragment.EMOJI_LIST_ARG, mEmojiAdapter.getSelectedLabels());

        NavHostFragment.findNavController(this).navigate(R.id.action_emoji_select_to_emoji_learn, arguments);
    }

    private void disableBackNavigation() {
        requireActivity().getOnBackPressedDispatcher().addCallback(getViewLifecycleOwner(), new OnBackPressedCallback(true) {
            @Override
            public void handleOnBackPressed() { }
        });
    }

}
