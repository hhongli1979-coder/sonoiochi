package java.com.mindspore.emojigame.ui;

import android.os.Bundle;
import android.text.SpannableString;
import android.text.style.UnderlineSpan;
import android.view.LayoutInflater;
import android.view.MenuItem;
import android.view.View;
import android.view.ViewGroup;
import android.widget.PopupMenu;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.fragment.app.Fragment;
import androidx.navigation.fragment.NavHostFragment;

import java.com.mindspore.emojigame.R;
import java.com.mindspore.emojigame.databinding.FragmentMainBinding;
import java.com.mindspore.emojigame.images.ImageHelper;
import java.com.mindspore.emojigame.images.ImageHelperImpl;

public class MainFragment extends Fragment implements View.OnClickListener, PopupMenu.OnMenuItemClickListener {

    private FragmentMainBinding mViewBinding;

    private ImageHelper mImageHelper;

    @Nullable
    @Override
    public View onCreateView(@NonNull LayoutInflater inflater, @Nullable ViewGroup container, @Nullable Bundle savedInstanceState) {
        mViewBinding = FragmentMainBinding.inflate(inflater);
        return mViewBinding.getRoot();
    }

    @Override
    public void onViewCreated(@NonNull View view, @Nullable Bundle savedInstanceState) {
        super.onViewCreated(view, savedInstanceState);

        mImageHelper = new ImageHelperImpl(requireContext());

        mViewBinding.smartAlbumButton.setOnClickListener(this);
        mViewBinding.emojiGameButton.setOnClickListener(this);
        mViewBinding.personalGestureButton.setOnClickListener(this);
        mViewBinding.menuButton.setOnClickListener(this);

        mViewBinding.personalGestureButton.setEnabled(false);

        String underlineText = getString(R.string.main_mind_spore_link);
        SpannableString content = new SpannableString(getString(R.string.main_info));
        content.setSpan(new UnderlineSpan(), 0, underlineText.length(), 0);
        mViewBinding.headerTextView.setText(content);

        mImageHelper.clearAllImages();
    }

    @Override
    public void onClick(View v) {
        if (v.getId() == R.id.smartAlbumButton) {
            // TODO: not implemented
        } else if (v.getId() == R.id.emojiGameButton) {
            NavHostFragment.findNavController(this).navigate(R.id.action_main_to_emoji_main);
        } else if (v.getId() == R.id.personalGestureButton) {
            // TODO: not implemented
        } else if (v.getId() == R.id.menuButton) {
            showMenu();
        }
    }

    @Override
    public boolean onMenuItemClick(MenuItem item) {
        if (item.getItemId() == R.id.settingItem) {
            NavHostFragment.findNavController(this).navigate(R.id.action_main_to_settings);
            return true;
        }

        if (item.getItemId() == R.id.aboutItem) {
            NavHostFragment.findNavController(this).navigate(R.id.action_main_to_about);
            return true;
        }

        return false;
    }

    private void showMenu() {
        try {
            PopupMenu popupMenu = new PopupMenu(requireContext(), mViewBinding.menuButton);
            popupMenu.inflate(R.menu.menu_main);
            popupMenu.setOnMenuItemClickListener(this);
            popupMenu.show();

        } catch (Exception ignored) { }
    }

}
