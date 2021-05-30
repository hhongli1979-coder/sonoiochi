package java.com.mindspore.emojigame.ui;

import android.graphics.Color;
import android.graphics.Paint;
import android.os.Bundle;
import android.view.LayoutInflater;
import android.view.View;
import android.view.ViewGroup;

import androidx.activity.OnBackPressedCallback;
import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.fragment.app.Fragment;
import androidx.navigation.fragment.NavHostFragment;

import com.github.mikephil.charting.charts.LineChart;
import com.github.mikephil.charting.components.Description;
import com.github.mikephil.charting.components.Legend;
import com.github.mikephil.charting.components.XAxis;
import com.github.mikephil.charting.components.YAxis;
import com.github.mikephil.charting.data.Entry;
import com.github.mikephil.charting.data.LineData;
import com.github.mikephil.charting.data.LineDataSet;
import com.github.mikephil.charting.interfaces.datasets.ILineDataSet;

import java.com.mindspore.MindSporeApi;
import java.com.mindspore.TrainingListener;
import java.com.mindspore.emojigame.R;
import java.com.mindspore.emojigame.data.CachedData;
import java.com.mindspore.emojigame.databinding.FragmentTrainingProcessBinding;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.concurrent.Future;

public class TrainingProcessFragment extends Fragment implements View.OnClickListener, TrainingListener {

    private FragmentTrainingProcessBinding mViewBinding;

    private Future<?> mCurrentTrainingFuture;

    @Nullable
    @Override
    public View onCreateView(@NonNull LayoutInflater inflater, @Nullable ViewGroup container, @Nullable Bundle savedInstanceState) {
        mViewBinding = FragmentTrainingProcessBinding.inflate(inflater);
        return mViewBinding.getRoot();
    }

    @Override
    public void onViewCreated(@NonNull View view, @Nullable Bundle savedInstanceState) {
        super.onViewCreated(view, savedInstanceState);

        mViewBinding.nextButton.setOnClickListener(this);

        initChartView(mViewBinding.accuracyChartView);
        initChartView(mViewBinding.lossChartView);

        mViewBinding.runningBoxView.setVisibility(View.VISIBLE);
        mViewBinding.nextButton.setVisibility(View.INVISIBLE);
        mCurrentTrainingFuture = MindSporeApi.train(CachedData.getInstance().getTrainingMap(), this);

        disableBackNavigation();
    }

    @Override
    public void onDestroyView() {
        super.onDestroyView();

        MindSporeApi.clearTrainingListener();

        if (mCurrentTrainingFuture != null && !mCurrentTrainingFuture.isDone() && !mCurrentTrainingFuture.isCancelled()) {
            mCurrentTrainingFuture.cancel(true);
        }
    }

    @Override
    public void onClick(View v) {
        if (v.getId() == R.id.nextButton) {
            NavHostFragment.findNavController(this).navigate(R.id.action_learning_process_to_emoji_test);
        }
    }

    private void initChartView(LineChart chartView) {
        chartView.setBackgroundColor(Color.WHITE);
        chartView.getDescription().setEnabled(true);

        chartView.setTouchEnabled(false);
        chartView.setDrawGridBackground(false);
        chartView.setDragEnabled(false);
        chartView.setScaleEnabled(false);
        chartView.setPinchZoom(true);
        chartView.getAxisRight().setEnabled(false);

        XAxis xAxis = chartView.getXAxis();
        xAxis.setPosition(XAxis.XAxisPosition.BOTTOM);
        xAxis.setDrawGridLines(false);
        xAxis.setDrawLabels(false);
        xAxis.setAxisMinimum(-5f);
        xAxis.setAxisMaximum(110f);
        xAxis.setAxisLineColor(Color.BLUE);

        YAxis yAxis = chartView.getAxisLeft();
        yAxis.setAxisMaximum(120f);
        yAxis.setAxisMinimum(-10f);
        yAxis.setDrawGridLines(false);
        yAxis.setDrawLabels(false);
        yAxis.setAxisLineColor(Color.BLUE);

        List<Entry> values = new ArrayList<>();
        values.add(new Entry(-10, -10));

        LineDataSet dataSet;
        dataSet = new LineDataSet(values, getString(R.string.training_chart_line_name));

        dataSet.setDrawIcons(false);
        dataSet.setFillColor(Color.WHITE);
        dataSet.setColor(Color.BLUE);
        dataSet.setCircleColor(Color.BLUE);
        dataSet.setLineWidth(2f);
        dataSet.setCircleRadius(1f);
        dataSet.setDrawCircleHole(false);
        dataSet.setFormLineWidth(1f);
        dataSet.setFormSize(15.f);
        dataSet.setValueTextSize(9f);
        dataSet.setDrawValues(false);
        dataSet.setDrawFilled(true);
        dataSet.setFillFormatter((set, dataProvider) ->
                chartView.getAxisLeft().getAxisMinimum()
        );

        ArrayList<ILineDataSet> dataSets = new ArrayList<>();
        dataSets.add(dataSet);

        chartView.setData(new LineData(dataSets));

        chartView.animateX(10);
        chartView.getLegend().setForm(Legend.LegendForm.LINE);
    }

    private final List<Entry> mAccuracyValues = new ArrayList<>();
    private final List<Entry> mLossValues = new ArrayList<>();

    @Override
    public void onTrainingStep(int epoch, float accuracy, float loss) {
        try {
            getActivity().runOnUiThread(() -> {
                updateCharts(epoch, accuracy, loss);

                if (mCurrentTrainingFuture.isDone()) {
                    mViewBinding.runningBoxView.setVisibility(View.INVISIBLE);
                    mViewBinding.nextButton.setVisibility(View.VISIBLE);
                }
            });
        } catch (Exception ignore) { }
    }

    private void updateCharts(int epoch, float accuracy, float loss) {
        try {
            mAccuracyValues.add(new Entry(epoch, accuracy));
            mLossValues.add(new Entry(epoch, loss));

            ((LineDataSet) mViewBinding.accuracyChartView.getData().getDataSetByIndex(0)).setValues(mAccuracyValues);
            ((LineDataSet) mViewBinding.lossChartView.getData().getDataSetByIndex(0)).setValues(mLossValues);

            updateChartDescription(mViewBinding.accuracyChartView, getString(R.string.training_current_accuracy_progress, (int) accuracy));
            updateChartDescription(mViewBinding.lossChartView, getString(R.string.training_current_loss_progress, (int) loss));

            mViewBinding.accuracyChartView.invalidate();
            mViewBinding.lossChartView.invalidate();

            mViewBinding.progressTitleView.setText(getString(R.string.training_epoch_progress, epoch, 100, epoch));
        } catch (Exception ignore) { }
    }

    private void updateChartDescription(LineChart chartView, String description) {
        Description d = new Description();
        d.setText(description);
        d.setTextSize(18f);
        d.setTextAlign(Paint.Align.LEFT);
        d.setPosition(50*getResources().getDisplayMetrics().density, 30*getResources().getDisplayMetrics().density);
        chartView.setDescription(d);
    }

    private void disableBackNavigation() {
        requireActivity().getOnBackPressedDispatcher().addCallback(getViewLifecycleOwner(), new OnBackPressedCallback(true) {
            @Override
            public void handleOnBackPressed() { }
        });
    }

}
