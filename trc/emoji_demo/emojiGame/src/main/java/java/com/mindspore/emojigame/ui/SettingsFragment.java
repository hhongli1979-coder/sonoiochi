package java.com.mindspore.emojigame.ui;

import android.content.res.Configuration;
import android.content.res.Resources;
import android.os.Bundle;
import android.view.LayoutInflater;
import android.view.View;
import android.view.ViewGroup;
import android.widget.RadioGroup;
import android.widget.SeekBar;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.constraintlayout.solver.Cache;
import androidx.fragment.app.Fragment;
import androidx.navigation.fragment.NavHostFragment;

import java.com.mindspore.emojigame.R;
import java.com.mindspore.emojigame.data.CachedData;
import java.com.mindspore.emojigame.databinding.FragmentSettingsBinding;
import java.util.Locale;


public class SettingsFragment extends Fragment implements RadioGroup.OnCheckedChangeListener, View.OnClickListener, SeekBar.OnSeekBarChangeListener {

    private FragmentSettingsBinding mViewBinding;

    @Nullable
    @Override
    public View onCreateView(@NonNull LayoutInflater inflater, @Nullable ViewGroup container, @Nullable Bundle savedInstanceState) {
        mViewBinding = FragmentSettingsBinding.inflate(inflater);
        return mViewBinding.getRoot();
    }

    @Override
    public void onViewCreated(@NonNull View view, @Nullable Bundle savedInstanceState) {
        super.onViewCreated(view, savedInstanceState);

        initLanguageUI();
        initDebugModeUI();
        initEmojiUI();

        mViewBinding.backButton.setOnClickListener(this);
    }

    @Override
    public void onClick(View v) {
        NavHostFragment.findNavController(this).navigateUp();
    }

    @Override
    public void onCheckedChanged(RadioGroup group, int checkedId) {
        if (group.getId() == R.id.languageGroup) {
            if (mViewBinding.chineseButton.getId() == checkedId) {
                changeLanguage((Locale) mViewBinding.chineseButton.getTag());
                return;
            }

            changeLanguage((Locale) mViewBinding.englishButton.getTag());
        } else {
            CachedData.getInstance().setDebugMode(mViewBinding.debugEnableButton.isChecked());
            updateDebugModeUI();
        }
    }

    @Override
    public void onProgressChanged(SeekBar seekBar, int progress, boolean fromUser) {
        CachedData.getInstance().setEmojiQuantity(progress+1);
        mViewBinding.emojiLabel.setText(getString(R.string.settings_emoji, progress+1));
    }

    @Override
    public void onStartTrackingTouch(SeekBar seekBar) { }

    @Override
    public void onStopTrackingTouch(SeekBar seekBar) { }

    private void initLanguageUI() {
        mViewBinding.englishButton.setTag(Locale.ENGLISH);
        mViewBinding.chineseButton.setTag(Locale.CHINESE);

        if (getResources().getConfiguration().locale.getLanguage().equals(Locale.CHINESE.getLanguage()))
            mViewBinding.languageGroup.check(mViewBinding.chineseButton.getId());
        else
            mViewBinding.languageGroup.check(mViewBinding.englishButton.getId());

        mViewBinding.languageGroup.setOnCheckedChangeListener(this);
    }

    private void initDebugModeUI() {
        mViewBinding.debugModeGroup.setOnCheckedChangeListener(this);
        updateDebugModeUI();
    }

    private void initEmojiUI() {
        mViewBinding.emojiCountBar.setProgress(CachedData.getInstance().getEmojiQuantity()-1);
        mViewBinding.emojiLabel.setText(getString(R.string.settings_emoji, CachedData.getInstance().getEmojiQuantity()));
        mViewBinding.emojiCountBar.setOnSeekBarChangeListener(this);
    }

    private void changeLanguage(Locale locale) {
        Locale.setDefault(locale);

        Resources resources = getResources();

        Configuration configuration = resources.getConfiguration();
        configuration.locale = locale;

        resources.updateConfiguration(configuration, resources.getDisplayMetrics());

        updateTextLocalization();
    }

    private void updateDebugModeUI() {
        if (CachedData.getInstance().isDebugMode()) mViewBinding.debugModeGroup.check(R.id.debugEnableButton);
        else mViewBinding.debugModeGroup.check(R.id.debugDisableButton);
    }

    private void updateTextLocalization() {
        mViewBinding.titleView.setText(R.string.settings_title);
        mViewBinding.languageLabel.setText(R.string.settings_language);
        mViewBinding.debugLabel.setText(R.string.settings_debug);
        mViewBinding.emojiLabel.setText(getString(R.string.settings_emoji, CachedData.getInstance().getEmojiQuantity()));
    }

}
