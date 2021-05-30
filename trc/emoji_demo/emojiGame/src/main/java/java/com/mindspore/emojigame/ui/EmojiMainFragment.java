package java.com.mindspore.emojigame.ui;

import android.os.Bundle;
import android.view.LayoutInflater;
import android.view.View;
import android.view.ViewGroup;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.fragment.app.Fragment;
import androidx.navigation.fragment.NavHostFragment;

import java.com.mindspore.emojigame.R;
import java.com.mindspore.emojigame.databinding.FragmentEmojiMainBinding;

public class EmojiMainFragment extends Fragment implements View.OnClickListener {

    private FragmentEmojiMainBinding mViewBinding;

    @Nullable
    @Override
    public View onCreateView(@NonNull LayoutInflater inflater, @Nullable ViewGroup container, @Nullable Bundle savedInstanceState) {
        mViewBinding = FragmentEmojiMainBinding.inflate(inflater);
        return mViewBinding.getRoot();
    }

    @Override
    public void onViewCreated(@NonNull View view, @Nullable Bundle savedInstanceState) {
        super.onViewCreated(view, savedInstanceState);

        mViewBinding.lettersButton.setOnClickListener(this);
        mViewBinding.trainingButton.setOnClickListener(this);
        mViewBinding.backButton.setOnClickListener(this);
    }

    @Override
    public void onClick(View v) {
        if (v.getId() == R.id.lettersButton) {
            NavHostFragment.findNavController(this).navigate(R.id.action_emoji_main_to_character_test);
        } else if (v.getId() == R.id.trainingButton) {
            mViewBinding.lettersButton.setEnabled(false);
            NavHostFragment.findNavController(this).navigate(R.id.action_emoji_main_to_emoji_select);
        } else if (v.getId() == R.id.backButton) {
            NavHostFragment.findNavController(this).navigateUp();
        }
    }

}
