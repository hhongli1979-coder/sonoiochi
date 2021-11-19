#include <iostream>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

int main() {
  int m, n;
  int i, j;
  char x;
  srand((unsigned) time(NULL));
  printf("请输入您要计算的矩阵的行数与列数：\n");
  scanf("%d %d", &m, &n);
  getchar();
  printf("请输入您所要进行的运算符号 + - * T     (T为转置)\n");
  scanf("%c", &x);
  int ajuzhen[m][n];
  int bjuzhen[m][n];
  int c = 0, h;
  int cjuzhen[m][n];
  switch (x) {
    case '+':
      printf("第一个矩阵为：\n");
      for (i = 0; i < m; i++) {
        for (j = 0; j < n; j++) {
          ajuzhen[i][j] = rand() % 30;

          printf("%d\t", ajuzhen[i][j]);
        }
        printf("\n");
      }
      printf("第二个矩阵为：\n");
      for (i = 0; i < m; i++) {
        for (j = 0; j < n; j++) {
          bjuzhen[i][j] = rand() % 30;

          printf("%d\t", bjuzhen[i][j]);
        }
        printf("\n");
      }
      // printf("%d\t",bjuzhen[0][1]);printf("%d\t",bjuzhen[0][2]);printf("%d\t",bjuzhen[4][1]);
      printf("两矩阵相加结果为：\n");
      for (i = 0; i < m; i++) {
        for (j = 0; j < n; j++) {
          //printf("%d %d\n",ajuzhen[i][j],bjuzhen[i][j]);
          ajuzhen[i][j] += bjuzhen[i][j];
          //printf("%d\t",bjuzhen[i][j]);

          printf("%d\t", ajuzhen[i][j]);
        }
        printf("\n");
      }


      break;


    case '-':
      printf("第一个矩阵为：\n");
      for (i = 0; i < m; i++) {
        for (j = 0; j < n; j++) {
          ajuzhen[i][j] = rand() % 300;

          printf("%d\t", ajuzhen[i][j]);
        }
        printf("\n");
      }
      printf("第二个矩阵为：\n");
      for (i = 0; i < m; i++) {
        for (j = 1; j <= n; j++) {
          bjuzhen[i][j] = rand() % 300;

          printf("%d\t", bjuzhen[i][j]);
        }
        printf("\n");
      }
      printf("两矩阵相减结果为：\n");
      for (i = 0; i < m; i++) {
        for (j = 0; j < n; j++) {
          cjuzhen[i][j] = ajuzhen[i][j] - bjuzhen[i][j];

          printf("%d\t", cjuzhen[i][j]);
        }
        printf("\n");
      }

      break;


    case '*':
      printf("第一个矩阵为：\n");
      for (i = 0; i < m; i++) {
        for (j = 0; j < n; j++) {
          ajuzhen[i][j] = rand() % 3;

          printf("%d\t", ajuzhen[i][j]);
        }
        printf("\n");
      }
      printf("第二个矩阵为：\n");
      for (i = 0; i < m; i++) {
        for (j = 0; j < n; j++) {
          bjuzhen[i][j] = rand() % 3;

          printf("%d\t", bjuzhen[i][j]);
        }
        printf("\n");
      }
      printf("两矩阵相乘结果为：\n");
      for (i = 0; i < m; i++) {
        for (j = 0; j < n; j++) {
          for (h = 0; h < m; h++) {
            c = c + ajuzhen[i][j] * bjuzhen[h][j];//矩阵的乘法是第一个矩阵的行和第二个矩阵的列上的对应元素相乘并相加然后成为结果矩阵中的一个元素
            //此处i是大循环，作为a矩阵的行，j作为a矩阵的列，由于b是列上的元素用于相乘，列不变行要变，而i是大循环变得是最不勤快的，故引入h作为b矩阵的行，j作为b矩阵的列
          }

          cjuzhen[i][j] = c;
          printf(" %d \t", cjuzhen[i][j]);
        }
        printf("\n");
      }

      break;


    case '/':
      printf("第一个矩阵为：\n");
      for (i = 0; i < m; i++) {
        for (j = 0; j < n; j++) {
          ajuzhen[i][j] = rand() % 3;

          //printf("%d\t", ajuzhen[i][j]);
        }
        printf("\n");
      }
      printf("第二个矩阵为：\n");
      for (i = 0; i < m; i++) {
        for (j = 0; j < n; j++) {
          bjuzhen[i][j] = rand() % 3;

          // printf("%d\t", bjuzhen[i][j]);
        }
        printf("\n");
      }
      printf("两矩阵相除结果为：\n");
      for (i = 0; i < m; i++) {
        for (j = 0; j < n; j++) {
          for (h = 0; h < m; h++) {
            c = c + ajuzhen[i][j] / bjuzhen[h][j];//矩阵的乘法是第一个矩阵的行和第二个矩阵的列上的对应元素相除并相加然后成为结果矩阵中的一个元素
            //此处i是大循环，作为a矩阵的行，j作为a矩阵的列，由于b是列上的元素用于相除，列不变行要变，而i是大循环变得是最不勤快的，故引入h作为b矩阵的行，j作为b矩阵的列
          }

          cjuzhen[i][j] = c;
          printf(" %d \t", cjuzhen[i][j]);
        }
        printf("\n");
      }

      break;

    case 'T':
      printf("转置前矩阵为：\n");
      for (i = 0; i < m; i++) {
        for (j = 0; j < n; j++) {
          ajuzhen[i][j] = rand() % 30;

          printf("%d\t", ajuzhen[i][j]);
        }
        printf("\n");
      }
      printf("\n");
      printf("转置后矩阵为：\n");
      i = 1;
      j = 1;
      for (i = 0; i < m; i++) {
        for (j = 0; j < n; j++) {
          bjuzhen[i][j] = ajuzhen[j][i];
          //printf("%d\t",ajuzhen[i][j]);
          printf("%d\t", bjuzhen[i][j]);
          //printf("%d\t",ajuzhen[2][3]);
          // printf("%d\t",ajuzhen[1][2]);
        }
        printf("\n");
      }
      printf("\n");
      break;
  }
  return 0;
}
